"""
PDF Invoice Data Extraction System
Uses multiple OCR techniques to extract and structure data from scanned invoices
"""

import os
import sys
from typing import Dict, List, Any
import json
from pathlib import Path

# PDF processing libraries
try:
    import pdfplumber
    import pdf2image
    from pdf2image import convert_from_path
except ImportError:
    print("Installing required libraries...")
    os.system("pip install pdfplumber pdf2image --break-system-packages")
    import pdfplumber
    from pdf2image import convert_from_path

# OCR libraries
try:
    import pytesseract
    from PIL import Image
except ImportError:
    print("Installing OCR libraries...")
    os.system("pip install pytesseract pillow --break-system-packages")
    import pytesseract
    from PIL import Image

# Additional libraries
try:
    import cv2
    import numpy as np
except ImportError:
    print("Installing image processing libraries...")
    os.system("pip install opencv-python-headless numpy --break-system-packages")
    import cv2
    import numpy as np

try:
    import pandas as pd
except ImportError:
    print("Installing pandas...")
    os.system("pip install pandas --break-system-packages")
    import pandas as pd

import re
from datetime import datetime


class InvoiceExtractor:
    """Extract structured data from invoice PDFs using multiple techniques"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.extracted_data = {
            'invoice_header': {},
            'line_items': [],
            'transaction_details': {},
            'query_references': [],
            'raw_text': [],
            'tables': []
        }
    
    def preprocess_image(self, image: Image.Image) -> Image.Image:
        """Preprocess image for better OCR accuracy"""
        # Convert PIL Image to OpenCV format
        img_array = np.array(image)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Apply thresholding to get binary image
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)
        
        # Convert back to PIL Image
        return Image.fromarray(denoised)
    
    def extract_with_pytesseract(self, image: Image.Image) -> str:
        """Extract text using Pytesseract OCR"""
        try:
            # Preprocess image
            processed_img = self.preprocess_image(image)
            
            # Configure Tesseract
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(processed_img, config=custom_config, lang='eng+deu')
            return text
        except Exception as e:
            print(f"Pytesseract extraction error: {e}")
            return ""
    
    def extract_with_pdfplumber(self) -> List[Dict]:
        """Extract tables and text using pdfplumber"""
        tables_data = []
        text_data = []
        
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    # Extract text
                    text = page.extract_text()
                    if text:
                        text_data.append({
                            'page': page_num,
                            'text': text
                        })
                    
                    # Extract tables
                    tables = page.extract_tables()
                    for table_num, table in enumerate(tables, 1):
                        if table:
                            tables_data.append({
                                'page': page_num,
                                'table_num': table_num,
                                'data': table
                            })
        except Exception as e:
            print(f"PDFPlumber extraction error: {e}")
        
        return tables_data, text_data
    
    def extract_invoice_header(self, text: str) -> Dict:
        """Extract invoice header information"""
        header = {}
        
        # Invoice number
        invoice_match = re.search(r'Invoice No[:\s]+(\d+)', text)
        if invoice_match:
            header['invoice_number'] = invoice_match.group(1)
        
        # Customer number
        customer_match = re.search(r'Customer No[:\s]+(\d+)', text)
        if customer_match:
            header['customer_number'] = customer_match.group(1)
        
        # Date
        date_match = re.search(r'Date[:\s]+(\d{1,2}\.?\s*\w+\s*\d{4})', text)
        if date_match:
            header['invoice_date'] = date_match.group(1)
        
        # Invoice period
        period_match = re.search(r'(\d{2}\.\d{2}\.\d{4})\s*-\s*(\d{2}\.\d{2}\.\d{4})', text)
        if period_match:
            header['period_start'] = period_match.group(1)
            header['period_end'] = period_match.group(2)
        
        # VAT number
        vat_match = re.search(r'VAT No\.?\s*([A-Z]{2}\d+)', text)
        if vat_match:
            header['vat_number'] = vat_match.group(1)
        
        # Customer info
        customer_name_match = re.search(r'(Musterkunde AG)', text)
        if customer_name_match:
            header['customer_name'] = customer_name_match.group(1)
        
        # Contact person
        contact_match = re.search(r'Name:\s*([^\n]+)', text)
        if contact_match:
            header['contact_person'] = contact_match.group(1).strip()
        
        # Phone
        phone_match = re.search(r'Phone:\s*([+\d\s-]+)', text)
        if phone_match:
            header['phone'] = phone_match.group(1).strip()
        
        # Amount totals
        total_match = re.search(r'Total[:\s]+([\d,\.]+)\s*€', text)
        if total_match:
            header['total_net'] = total_match.group(1)
        
        vat_amount_match = re.search(r'VAT\s+\d+\s*%[:\s]+([\d,\.]+)\s*€', text)
        if vat_amount_match:
            header['vat_amount'] = vat_amount_match.group(1)
        
        gross_match = re.search(r'Gross Amount incl\.\s*VAT[:\s]+([\d,\.]+)\s*€', text)
        if gross_match:
            header['gross_total'] = gross_match.group(1)
        
        return header
    
    def parse_line_items_from_table(self, tables: List[Dict]) -> List[Dict]:
        """Parse line items from extracted tables"""
        line_items = []
        
        for table_info in tables:
            table = table_info['data']
            if not table or len(table) < 2:
                continue
            
            # Look for service description table
            headers = table[0] if table[0] else []
            
            # Check if this looks like the main invoice table
            if any('Service Description' in str(cell) for cell in headers if cell):
                for row in table[1:]:
                    if row and len(row) >= 3:
                        service_desc = row[0] if row[0] else ""
                        
                        # Skip empty rows and totals
                        if not service_desc or 'Total' in service_desc or 'VAT' in service_desc:
                            continue
                        
                        try:
                            item = {
                                'service_description': service_desc.strip(),
                                'unit_price': row[1] if len(row) > 1 else "",
                                'quantity': row[2] if len(row) > 2 else "",
                                'total': row[3] if len(row) > 3 else ""
                            }
                            line_items.append(item)
                        except Exception as e:
                            print(f"Error parsing row: {e}")
        
        return line_items
    
    def extract_transaction_details(self, text: str) -> Dict:
        """Extract transaction fee details"""
        details = {}
        
        # Extract transaction types and amounts
        transaction_pattern = r'(T\d|G\d)[:]\s*([\d,\.]+)\s*€'
        matches = re.findall(transaction_pattern, text)
        
        for match in matches:
            transaction_type = match[0]
            amount = match[1]
            details[f'transaction_{transaction_type}'] = amount
        
        return details
    
    def extract_query_references(self, text: str) -> List[Dict]:
        """Extract query reference details from page 3"""
        references = []
        
        # Pattern to match reference codes
        ref_patterns = [
            r'([A-Z]+[/-]\d+)',
            r'(\*Not specified\*)',
            r'([A-Z]{2,}\s*\d+)'
        ]
        
        for pattern in ref_patterns:
            matches = re.findall(pattern, text)
            references.extend(matches)
        
        return list(set(references))  # Remove duplicates
    
    def convert_pdf_to_images(self) -> List[Image.Image]:
        """Convert PDF pages to images"""
        try:
            images = convert_from_path(self.pdf_path, dpi=300)
            return images
        except Exception as e:
            print(f"Error converting PDF to images: {e}")
            return []
    
    def extract_all(self) -> Dict[str, Any]:
        """Main extraction method combining all techniques"""
        print(f"Processing PDF: {self.pdf_path}")
        print("=" * 80)
        
        # Step 1: Extract with pdfplumber (best for structured data)
        print("\n[1/3] Extracting with PDFPlumber...")
        tables, text_segments = self.extract_with_pdfplumber()
        self.extracted_data['tables'] = tables
        
        # Combine all text
        combined_text = "\n\n".join([seg['text'] for seg in text_segments])
        
        # Step 2: Convert to images and use OCR
        print("\n[2/3] Converting PDF to images and applying OCR...")
        images = self.convert_pdf_to_images()
        
        ocr_texts = []
        for i, image in enumerate(images, 1):
            print(f"  Processing page {i}/{len(images)}...")
            ocr_text = self.extract_with_pytesseract(image)
            ocr_texts.append({
                'page': i,
                'text': ocr_text
            })
        
        self.extracted_data['raw_text'] = ocr_texts
        
        # Combine OCR text
        combined_ocr_text = "\n\n".join([item['text'] for item in ocr_texts])
        
        # Use the better text source
        full_text = combined_text if len(combined_text) > len(combined_ocr_text) else combined_ocr_text
        
        # Step 3: Parse structured data
        print("\n[3/3] Parsing structured data...")
        self.extracted_data['invoice_header'] = self.extract_invoice_header(full_text)
        self.extracted_data['line_items'] = self.parse_line_items_from_table(tables)
        self.extracted_data['transaction_details'] = self.extract_transaction_details(full_text)
        self.extracted_data['query_references'] = self.extract_query_references(full_text)
        
        print("\n✓ Extraction complete!")
        return self.extracted_data
    
    def save_results(self, output_dir: str = "outputs"):
        """Save extracted data in multiple formats"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as JSON
        json_path = os.path.join(output_dir, "extracted_invoice_data.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.extracted_data, f, indent=2, ensure_ascii=False)
        print(f"\n✓ JSON saved to: {json_path}")
        
        # Save as formatted text
        txt_path = os.path.join(output_dir, "extracted_invoice_data.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("EXTRACTED INVOICE DATA\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("INVOICE HEADER\n")
            f.write("-" * 80 + "\n")
            for key, value in self.extracted_data['invoice_header'].items():
                f.write(f"{key.replace('_', ' ').title()}: {value}\n")
            
            f.write("\n\nLINE ITEMS\n")
            f.write("-" * 80 + "\n")
            for i, item in enumerate(self.extracted_data['line_items'], 1):
                f.write(f"\nItem {i}:\n")
                for key, value in item.items():
                    f.write(f"  {key.replace('_', ' ').title()}: {value}\n")
            
            f.write("\n\nTRANSACTION DETAILS\n")
            f.write("-" * 80 + "\n")
            for key, value in self.extracted_data['transaction_details'].items():
                f.write(f"{key}: {value}\n")
            
            f.write("\n\nQUERY REFERENCES\n")
            f.write("-" * 80 + "\n")
            for ref in self.extracted_data['query_references']:
                f.write(f"  • {ref}\n")
        
        print(f"✓ Text report saved to: {txt_path}")
        
        # Save tables as CSV if available
        if self.extracted_data['tables']:
            for table_info in self.extracted_data['tables']:
                csv_filename = f"table_page{table_info['page']}_num{table_info['table_num']}.csv"
                csv_path = os.path.join(output_dir, csv_filename)
                
                df = pd.DataFrame(table_info['data'])
                df.to_csv(csv_path, index=False, encoding='utf-8')
                print(f"✓ Table saved to: {csv_path}")
        
        return output_dir


def display_results(extracted_data: Dict[str, Any]):
    """Display extracted results in a formatted manner"""
    print("\n" + "=" * 80)
    print("EXTRACTED INVOICE INFORMATION")
    print("=" * 80)
    
    # Invoice Header
    print("\n INVOICE HEADER")
    print("-" * 80)
    header = extracted_data['invoice_header']
    for key, value in header.items():
        print(f"  {key.replace('_', ' ').title():<25}: {value}")
    
    # Line Items
    print("\n\n LINE ITEMS")
    print("-" * 80)
    if extracted_data['line_items']:
        for i, item in enumerate(extracted_data['line_items'], 1):
            print(f"\n  Item #{i}:")
            for key, value in item.items():
                print(f"    {key.replace('_', ' ').title():<20}: {value}")
    else:
        print("  No line items extracted")
    
    # Transaction Details
    print("\n\n TRANSACTION DETAILS")
    print("-" * 80)
    if extracted_data['transaction_details']:
        for key, value in extracted_data['transaction_details'].items():
            print(f"  {key:<30}: {value} €")
    else:
        print("  No transaction details extracted")
    
    # Query References
    print("\n\n QUERY REFERENCES")
    print("-" * 80)
    if extracted_data['query_references']:
        for ref in extracted_data['query_references']:
            print(f"  • {ref}")
    else:
        print("  No query references extracted")
    
    # Tables Summary
    print("\n\n TABLES EXTRACTED")
    print("-" * 80)
    if extracted_data['tables']:
        for table in extracted_data['tables']:
            print(f"  • Page {table['page']}, Table {table['table_num']}: "
                  f"{len(table['data'])} rows")
    else:
        print("  No tables extracted")
    
    print("\n" + "=" * 80)


def main():
    """Main execution function"""
    # PDF path
    pdf_path = "sample_selectable.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return
    
    # Create extractor instance
    extractor = InvoiceExtractor(pdf_path)
    
    # Extract all data
    extracted_data = extractor.extract_all()
    
    # Display results
    display_results(extracted_data)
    
    # Save results
    output_dir = extractor.save_results()
    
    print(f"\n All results saved to: {output_dir}")
    print("\nExtraction complete! ✨")


if __name__ == "__main__":
    main()