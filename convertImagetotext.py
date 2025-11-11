import os
import pandas as pd
from PIL import Image
import pytesseract
import re
import openpyxl
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
import cv2
import numpy as np

# pip install pandas pillow pytesseract openpyxl opencv-python numpy

class AutoBankStatementExtractor:
    def __init__(self, image_path):
        self.image_path = image_path
        self.df = None
        self.raw_text = ""
        
    def preprocess_image(self):
        """
        Tiền xử lý ảnh để OCR chính xác hơn - tối ưu cho bảng sao kê
        """
        print("📷 Đang xử lý ảnh...")
        
        # Đọc ảnh
        img = cv2.imread(self.image_path)

        # Kiểm tra ảnh có được load thành công không
        if img is None:
            # Thêm thông tin debug hữu ích
            if not os.path.exists(self.image_path):
                raise FileNotFoundError(f"Image file not found: {self.image_path}")
            else:
                raise FileNotFoundError(f"Image file could not be read (unsupported/corrupt): {self.image_path}")

        # Chuyển sang grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Tăng kích thước ảnh để OCR tốt hơn (200% cho table data)
        scale_percent = 200
        width = int(gray.shape[1] * scale_percent / 100)
        height = int(gray.shape[0] * scale_percent / 100)
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
        
        # Cải thiện contrast với CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # Khử nhiễu nhẹ
        gray = cv2.fastNlMeansDenoising(gray, h=10)
        
        # Làm mịn nhẹ
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Threshold để tách chữ rõ ràng - dùng adaptive threshold cho table
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY, 11, 2)
        
        # Morphological operations để làm rõ text
        kernel = np.ones((1,1), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Lưu ảnh đã xử lý
        preprocessed_path = 'preprocessed_temp.png'
        cv2.imwrite(preprocessed_path, thresh)
        
        print("✓ Xử lý ảnh hoàn tất")
        return preprocessed_path
    
    def extract_text_from_image(self, preprocessed_path):
        """
        Trích xuất text từ ảnh bằng OCR
        """
        print("🔍 Đang đọc text từ ảnh...")
        
        try:
            img = Image.open(preprocessed_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Preprocessed image not found: {preprocessed_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to open preprocessed image '{preprocessed_path}': {e}")
        
        # Sử dụng Tesseract OCR với cấu hình tối ưu
        custom_config = r'--oem 3 --psm 6'
        
        # Thử cả tiếng Việt và tiếng Anh
        try:
            text = pytesseract.image_to_string(img, lang='vie+eng', config=custom_config)
        except:
            # Nếu không có Vietnamese, chỉ dùng English
            text = pytesseract.image_to_string(img, lang='eng', config=custom_config)
        
        self.raw_text = text
        print("✓ Đọc text hoàn tất")
        return text
    
    def parse_date(self, text):
        """
        Tìm tất cả ngày tháng trong text (DD/MM/YYYY)
        """
        dates = re.findall(r'\b(\d{2}/\d{2}/\d{4})\b', text)
        return dates
    
    def parse_amounts(self, text):
        """
        Tìm tất cả số tiền (có dấu phẩy/chấm)
        """
        # Tìm số có format: 1,234,567 hoặc 1.234.567
        amounts = re.findall(r'\b\d{1,3}(?:[.,]\d{3})+\b', text)
        return amounts
    
    def parse_doc_number(self, text):
        """
        Tìm số chứng từ (format: 5009.23905)
        """
        doc_nums = re.findall(r'\b(\d{4}\.\d{4,5})\b', text)
        return doc_nums
    
    def extract_transactions_by_lines(self):
        """
        Phương pháp 1: Trích xuất theo từng dòng
        """
        print("\n📊 Phương pháp 1: Phân tích theo dòng...")
        
        lines = self.raw_text.split('\n')
        transactions = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Tìm ngày trong dòng
            dates = self.parse_date(line)
            amounts = self.parse_amounts(line)
            doc_nums = self.parse_doc_number(line)
            
            # Nếu dòng có ngày và số tiền, có thể là giao dịch
            if dates and amounts:
                transaction = {
                    'Ngày GD/TNX Date': dates[0] if dates else '',
                    'Số CT/Doc No': doc_nums[0] if doc_nums else '',
                    'Số tiền ghi nợ/Debit': '',
                    'Số tiền ghi có/Credit': '',
                    'Số dư/Balance': '',
                    'Nội dung chi tiết/Transaction in detail': line
                }
                
                # Phân tích số tiền
                if len(amounts) >= 2:
                    # Giả sử: số đầu là Credit/Debit, số cuối là Balance
                    transaction['Số dư/Balance'] = amounts[-1]
                    transaction['Số tiền ghi có/Credit'] = amounts[0] if len(amounts) > 1 else ''
                elif len(amounts) == 1:
                    transaction['Số dư/Balance'] = amounts[0]
                
                transactions.append(transaction)
                print(f"  ✓ Dòng {i}: Tìm thấy {len(dates)} ngày, {len(amounts)} số tiền")
        
        print(f"✓ Tìm thấy {len(transactions)} giao dịch tiềm năng")
        return transactions
    
    def extract_transactions_by_pattern(self):
        """
        Phương pháp 2: Trích xuất bằng pattern matching nâng cao
        """
        print("\n📊 Phương pháp 2: Phân tích bằng pattern...")
        
        # Pattern: Date | Doc# | Amount | Amount | Description
        pattern = r'(\d{2}/\d{2}/\d{4})\s+(\d{4}\.\d{4,5})?\s*([\d,.]+)?\s*([\d,.]+)?\s*(.+?)(?=\d{2}/\d{2}/\d{4}|$)'
        
        matches = re.finditer(pattern, self.raw_text, re.DOTALL)
        
        transactions = []
        for match in matches:
            date, doc_no, amount1, amount2, description = match.groups()
            
            transaction = {
                'Ngày GD/TNX Date': date or '',
                'Số CT/Doc No': doc_no or '',
                'Số tiền ghi nợ/Debit': '',
                'Số tiền ghi có/Credit': amount1 or '',
                'Số dư/Balance': amount2 or '',
                'Nội dung chi tiết/Transaction in detail': description.strip() if description else ''
            }
            transactions.append(transaction)
        
        print(f"✓ Tìm thấy {len(transactions)} giao dịch")
        return transactions
    
    def extract_transactions_by_table(self):
        """
        Phương pháp 3: Trích xuất theo cấu trúc bảng với phát hiện cột
        """
        print("\n📊 Phương pháp 3: Phân tích cấu trúc bảng với column detection...")
        
        # Lấy text với thông tin vị trí
        preprocessed_path = self.preprocess_image()
        img = Image.open(preprocessed_path)
        
        # Lấy dữ liệu với bounding boxes
        data = pytesseract.image_to_data(img, lang='vie+eng', output_type=pytesseract.Output.DICT)
        
        # Phân tích vị trí cột dựa trên X coordinates
        # Columns: STT | Date | Doc No | Debit | Credit | Balance | Details
        column_ranges = self._detect_column_ranges(data)
        
        # Nhóm text theo hàng (dựa vào tọa độ Y)
        rows = {}
        for i in range(len(data['text'])):
            if int(data['conf'][i]) > 30:  # Chỉ lấy text có độ tin cậy > 30%
                text = data['text'][i].strip()
                if text:
                    y = data['top'][i]
                    x = data['left'][i]
                    width = data['width'][i]
                    
                    # Nhóm theo Y (với tolerance 15 pixels cho multi-line text)
                    y_group = round(y / 15) * 15
                    
                    if y_group not in rows:
                        rows[y_group] = []
                    
                    # Xác định cột dựa trên X position
                    col_type = self._identify_column(x, column_ranges)
                    rows[y_group].append((x, text, col_type, width))
        
        # Sắp xếp và ghép text theo hàng và cột
        transactions = []
        for y in sorted(rows.keys()):
            # Nhóm text theo cột
            row_data = sorted(rows[y], key=lambda x: x[0])
            
            # Tạo dictionary cho từng cột
            row_dict = {
                'stt': [],
                'date': [],
                'doc_no': [],
                'debit': [],
                'credit': [],
                'balance': [],
                'details': []
            }
            
            for x, text, col_type, width in row_data:
                if col_type in row_dict:
                    row_dict[col_type].append(text)
            
            # Ghép text trong mỗi cột
            stt_text = ' '.join(row_dict['stt'])
            date_text = ' '.join(row_dict['date'])
            doc_no_text = ' '.join(row_dict['doc_no'])
            debit_text = ' '.join(row_dict['debit'])
            credit_text = ' '.join(row_dict['credit'])
            balance_text = ' '.join(row_dict['balance'])
            details_text = ' '.join(row_dict['details'])
            
            # Kiểm tra xem có phải hàng giao dịch không (phải có STT và ngày)
            if re.search(r'\d{2}/\d{2}/\d{4}', date_text) and re.search(r'\d+', stt_text):
                transaction = {
                    'STT': stt_text,
                    'Ngày GD/TNX Date': date_text.strip(),
                    'Số CT/Doc No': doc_no_text.strip(),
                    'Số tiền ghi nợ/Debit': self._clean_amount(debit_text),
                    'Số tiền ghi có/Credit': self._clean_amount(credit_text),
                    'Số dư/Balance': self._clean_amount(balance_text),
                    'Nội dung chi tiết/Transaction in detail': details_text.strip()
                }
                transactions.append(transaction)
                print(f"  ✓ Row {stt_text}: {date_text} | Doc: {doc_no_text} | Credit: {credit_text} | Balance: {balance_text}")
        
        print(f"✓ Tìm thấy {len(transactions)} giao dịch")
        return transactions
    
    def _detect_column_ranges(self, ocr_data):
        """
        Tự động phát hiện vị trí các cột dựa trên header
        """
        # Tìm vị trí của các header để xác định column boundaries
        x_positions = []
        for i in range(len(ocr_data['text'])):
            text = ocr_data['text'][i].strip().lower()
            if text and int(ocr_data['conf'][i]) > 50:
                x = ocr_data['left'][i]
                # Tìm các từ khóa của header
                if any(keyword in text for keyword in ['stt', 'ngày', 'date', 'số ct', 'doc', 'ghi nợ', 'debit', 'ghi có', 'credit', 'số dư', 'balance', 'nội dung', 'detail']):
                    x_positions.append(x)
        
        if not x_positions:
            # Nếu không tìm thấy header, dùng giá trị mặc định (% of image width)
            # Giả sử image width ~2000px sau resize
            return {
                'stt': (0, 150),
                'date': (150, 350),
                'doc_no': (350, 550),
                'debit': (550, 750),
                'credit': (750, 950),
                'balance': (950, 1250),
                'details': (1250, 9999)
            }
        
        # Sort và ước lượng boundaries
        x_positions = sorted(set(x_positions))
        
        # Tạo column ranges dựa trên detected positions
        if len(x_positions) >= 4:
            return {
                'stt': (0, x_positions[0] + 50),
                'date': (x_positions[0], x_positions[1] if len(x_positions) > 1 else x_positions[0] + 200),
                'doc_no': (x_positions[1] if len(x_positions) > 1 else x_positions[0] + 200, 
                          x_positions[2] if len(x_positions) > 2 else x_positions[0] + 400),
                'debit': (x_positions[2] if len(x_positions) > 2 else x_positions[0] + 400,
                         x_positions[3] if len(x_positions) > 3 else x_positions[0] + 600),
                'credit': (x_positions[3] if len(x_positions) > 3 else x_positions[0] + 600,
                          x_positions[4] if len(x_positions) > 4 else x_positions[0] + 800),
                'balance': (x_positions[4] if len(x_positions) > 4 else x_positions[0] + 800,
                           x_positions[5] if len(x_positions) > 5 else x_positions[0] + 1100),
                'details': (x_positions[5] if len(x_positions) > 5 else x_positions[0] + 1100, 9999)
            }
        else:
            # Fallback to default
            return {
                'stt': (0, 150),
                'date': (150, 350),
                'doc_no': (350, 550),
                'debit': (550, 750),
                'credit': (750, 950),
                'balance': (950, 1250),
                'details': (1250, 9999)
            }
    
    def _identify_column(self, x_pos, column_ranges):
        """
        Xác định text thuộc cột nào dựa trên X position
        """
        for col_name, (x_min, x_max) in column_ranges.items():
            if x_min <= x_pos < x_max:
                return col_name
        return 'details'  # Default to details if out of range
    
    def _clean_amount(self, amount_text):
        """
        Làm sạch và format số tiền
        """
        # Loại bỏ ký tự không phải số, dấu phẩy, dấu chấm
        cleaned = re.sub(r'[^\d,.]', '', amount_text)
        # Giữ nguyên format với dấu phẩy/chấm
        return cleaned if cleaned else ''
    
    def smart_extract(self):
        """
        Kết hợp cả 3 phương pháp và chọn kết quả tốt nhất
        """
        print("\n" + "="*70)
        print("🚀 BẮT ĐẦU TRÍCH XUẤT TỰ ĐỘNG")
        print("="*70)
        
        # Tiền xử lý ảnh
        preprocessed_path = self.preprocess_image()
        
        # Trích xuất text
        self.raw_text = self.extract_text_from_image(preprocessed_path)
        
        print("\n📄 Text đã trích xuất (200 ký tự đầu):")
        print(self.raw_text[:200] + "...")
        
        # Ưu tiên phương pháp 3 (table-based) cho bank statements
        print("\n🎯 Ưu tiên: Phương pháp phát hiện cấu trúc bảng...")
        method3_results = self.extract_transactions_by_table()
        
        # Nếu method 3 không tìm thấy đủ data, thử các phương pháp khác
        if len(method3_results) < 3:
            print("⚠️ Kết quả ít, thử các phương pháp bổ sung...")
            method1_results = self.extract_transactions_by_lines()
            method2_results = self.extract_transactions_by_pattern()
            
            # Chọn phương pháp có nhiều kết quả nhất
            all_methods = [
                ('Phân tích theo dòng', method1_results),
                ('Pattern matching', method2_results),
                ('Cấu trúc bảng', method3_results)
            ]
            
            best_method_name, best_results = max(all_methods, key=lambda x: len(x[1]))
            print(f"\n🏆 Chọn phương pháp: {best_method_name}")
        else:
            best_results = method3_results
            best_method_name = 'Cấu trúc bảng với column detection'
        
        print(f"📈 Tìm thấy: {len(best_results)} giao dịch")
        print("="*70)
        
        # Tạo DataFrame
        if best_results:
            self.df = pd.DataFrame(best_results)
            # Sắp xếp theo STT nếu có
            if 'STT' in self.df.columns:
                # Extract numeric part from STT for sorting
                self.df['_stt_num'] = self.df['STT'].str.extract(r'(\d+)').astype(float)
                self.df = self.df.sort_values('_stt_num').drop('_stt_num', axis=1)
                self.df = self.df.reset_index(drop=True)
        else:
            print("\n⚠️ CẢNH BÁO: Không tìm thấy giao dịch nào!")
            print("Gợi ý:")
            print("  1. Kiểm tra chất lượng ảnh (độ phân giải, độ nét)")
            print("  2. Đảm bảo text rõ ràng, không bị mờ")
            print("  3. Cài đặt Tesseract OCR đúng cách")
            print("  4. Thử chụp lại ảnh với ánh sáng tốt hơn")
        
        return self.df
    
    def save_raw_text(self, output_path='extracted_text.txt'):
        """
        Lưu text gốc để debug
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(self.raw_text)
        print(f"\n💾 Đã lưu text gốc vào: {output_path}")
    
    def save_to_excel(self, output_path='bank_statement_auto.xlsx'):
        """
        Lưu kết quả ra Excel với format đẹp
        """
        if self.df is None or len(self.df) == 0:
            print("\n❌ Không có dữ liệu để xuất Excel")
            return
        
        print(f"\n📊 Đang xuất Excel: {output_path}...")
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            self.df.to_excel(writer, sheet_name='Transactions', index=False, startrow=1)
            
            workbook = writer.book
            worksheet = writer.sheets['Transactions']
            
            # Xác định số cột
            num_cols = len(self.df.columns)
            last_col_letter = chr(64 + num_cols)  # A=1, B=2, etc.
            
            # Tiêu đề
            worksheet['A1'] = 'SAO KÊ NGÂN HÀNG - TỰ ĐỘNG TRÍCH XUẤT'
            worksheet['A1'].font = Font(size=14, bold=True, color='FFFFFF')
            worksheet['A1'].fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
            worksheet['A1'].alignment = Alignment(horizontal='center', vertical='center')
            worksheet.merge_cells(f'A1:{last_col_letter}1')
            
            # Header
            header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
            header_font = Font(bold=True, color='FFFFFF', size=11)
            
            for cell in worksheet[2]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            
            # Border
            thin_border = Border(
                left=Side(style='thin'),
                right=Side(style='thin'),
                top=Side(style='thin'),
                bottom=Side(style='thin')
            )
            
            # Format cells
            for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row, min_col=1, max_col=num_cols):
                for cell in row:
                    cell.border = thin_border
                    cell.alignment = Alignment(vertical='top', wrap_text=True)
                    
                    # Right-align numeric columns (Debit, Credit, Balance)
                    col_header = worksheet.cell(2, cell.column).value
                    if col_header and any(key in str(col_header) for key in ['Debit', 'Credit', 'Balance', 'nợ', 'có', 'dư']):
                        cell.alignment = Alignment(horizontal='right', vertical='top')
            
            # Độ rộng cột động
            if 'STT' in self.df.columns:
                column_widths = {'A': 8, 'B': 15, 'C': 15, 'D': 18, 'E': 18, 'F': 18, 'G': 70}
            else:
                column_widths = {'A': 15, 'B': 15, 'C': 18, 'D': 18, 'E': 18, 'F': 70}
            
            for col, width in column_widths.items():
                if ord(col) - 64 <= num_cols:
                    worksheet.column_dimensions[col].width = width
            
            worksheet.row_dimensions[1].height = 25
            worksheet.row_dimensions[2].height = 35
            worksheet.freeze_panes = 'A3'
        
        print(f"✅ Đã lưu Excel: {output_path}")
        print(f"📝 Tổng số giao dịch: {len(self.df)}")
    
    def display_summary(self):
        """
        Hiển thị tóm tắt kết quả
        """
        if self.df is None or len(self.df) == 0:
            print("\n❌ Không có dữ liệu")
            return
        
        print("\n" + "="*80)
        print("📊 TÓM TẮT KẾT QUẢ")
        print("="*80)
        print(f"✓ Tổng số giao dịch: {len(self.df)}")
        print(f"✓ Các cột: {len(self.df.columns)}")
        
        print("\n📋 Các cột đã trích xuất:")
        for i, col in enumerate(self.df.columns, 1):
            non_empty = self.df[col].astype(str).str.strip().ne('').sum()
            print(f"  {i}. {col} ({non_empty}/{len(self.df)} có dữ liệu)")
        
        print("\n📄 5 giao dịch đầu tiên:")
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', 50)
        print(self.df.head(5).to_string(index=False))
        
        # Hiển thị một giao dịch mẫu chi tiết
        if len(self.df) > 0:
            print("\n📝 Giao dịch mẫu chi tiết (row 0):")
            for col in self.df.columns:
                value = self.df.iloc[0][col]
                print(f"  • {col}: {value}")
        
        print("="*80)


def main():
    """
    Hàm chính - Chạy chương trình
    """
    import sys
    
    # Hỗ trợ command line argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # ⚠️ THAY ĐỔI ĐƯỜNG DẪN ẢNH Ở ĐÂY
        image_path = "D:\\PDFToText\\z7212736410020_d22c73ac59a625041ad11662cd39887a.jpg"
    
    print("="*80)
    print("🏦 TRÍCH XUẤT TỰ ĐỘNG SAO KÊ NGÂN HÀNG")
    print("="*80)
    print(f"📁 File ảnh: {image_path}")
    
    try:
        # Khởi tạo
        extractor = AutoBankStatementExtractor(image_path)
        
        # Trích xuất dữ liệu tự động
        df = extractor.smart_extract()
        
        # Lưu text gốc để kiểm tra
        extractor.save_raw_text('extracted_text.txt')
        
        # Hiển thị kết quả
        extractor.display_summary()
        
        # Xuất Excel
        if df is not None and len(df) > 0:
            extractor.save_to_excel('bank_statement_auto.xlsx')
            print("\n✅ HOÀN TẤT!")
            print(f"📂 Kết quả:")
            print(f"  • Excel: bank_statement_auto.xlsx")
            print(f"  • Raw text: extracted_text.txt")
            print(f"  • Preprocessed image: preprocessed_temp.png")
        else:
            print("\n⚠️ Không trích xuất được dữ liệu. Vui lòng:")
            print("  1. Kiểm tra file extracted_text.txt để xem text OCR")
            print("  2. Đảm bảo ảnh rõ nét và có độ phân giải cao")
            print("  3. Kiểm tra Tesseract OCR đã cài đặt đúng")
        
    except FileNotFoundError as e:
        print(f"\n❌ LỖI: {str(e)}")
        print("\nVui lòng:")
        print("  1. Kiểm tra đường dẫn file")
        print("  2. Đảm bảo file ảnh tồn tại")
        print("  3. Chạy với: python convertImagetotext.py <đường_dẫn_ảnh>")
    except Exception as e:
        print(f"\n❌ LỖI: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\nGợi ý khắc phục:")
        print("  1. Cài đặt thư viện: pip install pandas pillow pytesseract openpyxl opencv-python numpy")
        print("  2. Cài đặt Tesseract OCR: https://github.com/tesseract-ocr/tesseract")
        print("  3. Kiểm tra ảnh có đúng format (jpg, png)")

if __name__ == "__main__":
    main()