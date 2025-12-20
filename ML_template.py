import tempfile
import cv2
import os
import fitz
from doctr.models import ocr_predictor
from doctr.io import DocumentFile
import json
import re
from pdfminer.high_level import extract_text
from dateutil.parser import parse
from dateutil import parser
import pandas as pd
from datetime import datetime
import requests
from fuzzywuzzy import fuzz  # noqa: F401
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import numpy as np
from pdf2image import convert_from_path
import gc
import torch
import psutil

# --- Set your poppler path here ---
POPPLER_PATH = r"C:\poppler-24.08.0\poppler-24.08.0\Library\bin"
pytesseract.pytesseract.tesseract_cmd = r"D:\old_apps_\Tesseract-OCR\Tesseract-OCR\tesseract.exe"


# ===== Memory Cleanup Utilities =====
def force_memory_cleanup(note=""):
    gc.collect()

    if 'torch' in globals() and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    try:
        process = psutil.Process(os.getpid())
        mem_mb = process.memory_info().rss / (1024 * 1024)
        print(f"[MEM CLEANUP] {note} → CPU usage: {mem_mb:.2f} MB")
    except Exception as e:
        print(f"[MEM CLEANUP] Failed to read CPU memory: {e}")

    gc.collect()


def check_memory_limit(cpu_limit_mb=4000, gpu_limit_mb=None):
    try:
        process = psutil.Process(os.getpid())
        cpu_mem_mb = process.memory_info().rss / (1024 * 1024)
        if cpu_mem_mb > cpu_limit_mb:
            print(f"[MEMORY ALERT] CPU usage {cpu_mem_mb:.2f} MB > {cpu_limit_mb} MB")
            force_memory_cleanup("High CPU memory")

        if 'torch' in globals() and torch.cuda.is_available() and gpu_limit_mb is not None:
            gpu_mem_used = torch.cuda.memory_allocated() / (1024 * 1024)
            if gpu_mem_used > gpu_limit_mb:
                print(f"[MEMORY ALERT] GPU usage {gpu_mem_used:.2f} MB > {gpu_limit_mb} MB")
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
    except Exception as e:
        print(f"[MEMORY CHECK] Failed: {e}")

    gc.collect()


# ===== Load OCR Model =====
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using OCR device: {device.upper()}")
ocr_model = ocr_predictor(pretrained=True).to(device)
gc.collect()


# ===== Image Preprocessing =====
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return blur


# ===== OCR Confidence Calculation =====
def get_ocr_confidence(image):
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "temp.png")
        Image.fromarray(image).save(img_path)
        doc = DocumentFile.from_images(img_path)
        result = ocr_model(doc)

    confidences = [
        word.confidence
        for block in result.pages[0].blocks
        for line in block.lines
        for word in line.words
        if hasattr(word, "confidence")
    ]
    avg_conf = np.mean(confidences) if confidences else 0
    return avg_conf, result


# ===== Rotation Handling =====
def rotate_image(image, angle):
    if angle == 0:
        return image
    elif angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def estimate_rotation_angle(image):
    try:
        osd = pytesseract.image_to_osd(image)
        match = re.search(r"Rotate: (\d+)", osd)
        if match:
            return int(match.group(1))
    except Exception:
        pass
    return 0


def find_best_rotation(image):
    estimated_angle = estimate_rotation_angle(image)
    rotated = rotate_image(image, estimated_angle)
    conf, result = get_ocr_confidence(rotated)

    if conf < 0.75:
        best_conf, best_result, best_angle = conf, result, estimated_angle
        for angle in [0, 90, 180, 270]:
            if angle == estimated_angle:
                continue
            rotated_img = rotate_image(image, angle)
            c, r = get_ocr_confidence(rotated_img)
            if c > best_conf:
                best_conf, best_result, best_angle = c, r, angle
            del rotated_img, c
            gc.collect()
        return best_angle, best_result
    return estimated_angle, result


# ===== Extract Text =====
def extract_text_from_result(result):
    lines = [
        " ".join([word.value for word in line.words])
        for block in result.pages[0].blocks
        for line in block.lines
    ]
    return "\n".join(lines)


# ===== Main PDF Processing =====
def process_pdf(pdf_path, output_txt_path, save_rotated=False):
    pages = convert_from_path(pdf_path, poppler_path=POPPLER_PATH, dpi=200)

    # CLEAR FILE FIRST
    open(output_txt_path, "w", encoding="utf-8").close()

    for i, page in enumerate(pages):
        print(f"\nProcessing Page {i + 1}/{len(pages)}")

        page_cv = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
        del page
        page_cv = preprocess_image(page_cv)

        best_angle, best_result = find_best_rotation(page_cv)
        print(f"Selected rotation: {best_angle}°")

        if save_rotated:
            rotated_img = rotate_image(page_cv, best_angle)
            cv2.imwrite(f"rotated_page_{i + 1}.png", rotated_img)
            del rotated_img

        extracted_text = extract_text_from_result(best_result)

        # ⬇⬇⬇ *** WRITE TEXT IMMEDIATELY TO FILE *** ⬇⬇⬇
        with open(output_txt_path, "a", encoding="utf-8") as f:
            f.write(extracted_text + "\n\n")

        force_memory_cleanup(f"After page {i + 1}")
        check_memory_limit(cpu_limit_mb=4000, gpu_limit_mb=2000)

        del page_cv, best_result, extracted_text
        gc.collect()

    print(f"\n✔ Extraction Completed → {output_txt_path}")
    force_memory_cleanup("Final cleanup")


# ===== Simple Text Loader =====
def pdf_extraction(txtfile_path):
    try:
        with open(txtfile_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        print(f"File not found: {txtfile_path}")

def clean_text(s):
    s = re.sub(r"\s+"," ",s)
    return re.sub(r'[^A-Za-z0-9\s/]', '', s).strip().upper()

def normalize(value):
    # Handle invalid zero formats
    if value in {".00","0,00","$0,00.","so.od","s0.00","0.","S0.00",".0", "0.00", "so.00","00", "00.", "0.", ".00.","o.od","0,00", "0.0","o.00","0.oo","000","o,00","o,o","O.00","O.OO","o.0d","s0.00","o.00","0.00","0.00","0.00","0.0","$o.00"}:
        return "0.00"
    if r"S0.00" in value:
        return "0.00"
    value=value.replace(" ","")
    # If there's a single comma and no dot, replace comma with dot
    if value.count('.') > 1:
            parts = value.split('.')
            value = parts[0] + '.' + ''.join(parts[1:])  # Keep only the first dot
    if value.count('.') == 0 and value.count(',') == 1:
        value = value.replace(',', '.')

    

    value = value.strip().replace("$","")
    value = re.sub(r":",".",value)
    value = value.rstrip(".")  # Remove trailing dot if any
    value = value.replace(",","")
    value = value.replace("S","")
    value = value.replace("I","1").replace("B","8")
    
    if len(value) > 5:
        value = value.replace(".", "")
        value = value[:-2] + "." + value[-2:]
    
    return value


def extract_name_parts(name):
        raw_name = name.strip().upper()
 
        # Handle LASTNAME.FIRST MIDDLE (dot-based, no comma)
        if "." in raw_name and "," not in raw_name:
            parts = raw_name.split(".")
            if len(parts) == 2:
                last_name = parts[0].strip()
                remaining = parts[1].strip().split()
                first_name = remaining[0] if len(remaining) > 0 else ""
                middle_name = remaining[1] if len(remaining) > 1 else ""
                return first_name, middle_name, last_name
 
        # Clean up special characters but preserve comma
        full_name = re.sub(r'[^\w\s,]', ' ', raw_name)
        first_name = middle_name = last_name = ""
 
        comma_parts = [part.strip() for part in full_name.split(",") if part.strip()]
 
        # Case: LASTNAME, FIRST MIDDLE
        if len(comma_parts) == 2:
            pre_comma = comma_parts[0].split()
            post_comma = comma_parts[1].split()
 
            # Special case: 3 or more words before comma → Middle + Last name
            if len(pre_comma) >= 3 and len(post_comma) == 1:
                middle_name = pre_comma[0]
                last_name = " ".join(pre_comma[1:])
                first_name = post_comma[0]
                return first_name.strip(), middle_name.strip(), last_name.strip()
 
            # Special case: last name has 2 words (e.g., "PHILLIPS LEE, KAREN K")
            if len(pre_comma) == 2 and len(post_comma) >= 1:
                last_name = " ".join(pre_comma)
                first_name = post_comma[0]
                middle_name = " ".join(post_comma[1:]) if len(post_comma) > 1 else ""
                return first_name.strip(), middle_name.strip(), last_name.strip()
 
            # Original handling
            last_name = comma_parts[0]  # Entire part before comma is LAST NAME
            first_middle = comma_parts[1].split()
 
            if len(first_middle) > 0:
                first_name = first_middle[0]
            if len(first_middle) > 1:
                middle_name = " ".join(first_middle[1:])
            if len(first_middle) > 2:
                middle_name = first_middle[1]
                last_name = "".join(first_middle[2:])
 
            middle_last = [last_name.strip() for last_name in last_name.split() if last_name.strip()]
            if len(middle_last) > 1:
                middle_name = middle_last[0]
                last_name = middle_last[1]
 
            if len(first_middle) == 2 and len(last_name) == 2:
                if len(first_middle) > 0:
                    first_name = first_middle[0]
                if len(first_middle) > 1:
                    middle_name = " ".join(first_middle[1:])
                last_name = comma_parts[0]
 
        elif len(comma_parts) == 3:
            last_name = comma_parts[0]
            first_name = comma_parts[1]
            middle_name = comma_parts[2]
 
        else:
            # Fallback: no comma
            name_parts = full_name.split()
            if len(name_parts) >= 3:
                first_name = name_parts[0]
                middle_name = name_parts[1]
                last_name = " ".join(name_parts[2:])
            elif len(name_parts) == 2:
                first_name = name_parts[0]
                last_name = name_parts[1]
            elif len(name_parts) == 1:
                first_name = name_parts[0]
 
        return first_name.strip().replace(",", ""), middle_name.strip().replace(",", ""), last_name.strip().replace(",", "").replace("1","I")
 
 
 

def extract_transtactions(text,pdf_path):

    try:
        trns_json ={"transaction_id": "",
        "job_id": "",
        "npi": "",
        "tax_id": "",
        "payment_method": "",
        "check_number": "",
        "check_date": "",
        "check_amount": "",
        "Default_npi": "",
        "remaining_amount": "",
        "check_page_no": "1",
        "from_page": "",
        "to_page": "",
        "payee_name": "",
        "payee_address": "",
        "payee_city": "",
        "payee_state": "",
        "payee_zip_code": "",
        "payer_name": "",
        "default_payer_name": "",
        "payer_id": "",
        "experian_payer_id": "",
        "payer_address": "",
        "payer_city": "",
        "payer_state": "",
        "payer_zip_code": "",
        "Insurance": "",
        "claims_data": [],
        "plb_data": [{
            "Reason Code": "",
            "FCN / Other Identifier (Manually Enter From EOB)": "",
            "Amount": ""
        }]
    }
        
        import fitz  # PyMuPDF
        
        try:
            doc = fitz.open(pdf_path)
            page_count = len(doc)   # safer than doc.page_count
            trns_json["from_page"] = "1"
            trns_json["to_page"] = str(page_count)
        except Exception as e:
            print("counting error:", e)
    
 ##############################################################################################################          
                
        # cleaned_date = re.search(r'\d*\_[A-Z]{3,5}\_[A-Z]{3,5}\_(\d{8})\d*', pdf_name)
        # if cleaned_date:
        #     cleaned_date = cleaned_date.group(1)
        # else:
        #     cleaned_date = ""
 
        # if re.match(r'^\d{8}$', cleaned_date):
        #     try:
        #         month1 = cleaned_date[4:6]
        #         day1 = cleaned_date[6:8]
        #         year = cleaned_date[:4]
 
        #         from_date = parser.parse(f"{month1}-{day1}-{year}").strftime('%m-%d-%Y')
        #         trns_json["check_date"] = from_date
 
        #     except ValueError:
        #         trns_json["check_date"] = ""
 
 ###############################################################################patt###############################

        period_find_pattern = r"Paid\s?Date[:;]\s?(\d{1,2}/\d{1,2}/\d{1,4})"
        pattern_2=r"Issue\s?Date[:;]\s?(\d{1,2}/\d{1,2}/\d{1,4})"
        
        date_ranges = re.findall(period_find_pattern, text, re.MULTILINE)
        if not date_ranges:
            date_ranges = re.findall(pattern_2, text, re.MULTILINE)
       
        # Date formatting function
        def format_date(raw_date):
            # Normalize separators
            raw_date = raw_date.replace(" ", "").replace("-", "/")
            try:
                dt = datetime.strptime(raw_date.strip(), "%m/%d/%Y")
            except ValueError:
                try:
                    dt = datetime.strptime(raw_date.strip(), "%m/%d/%y")
                except ValueError:
                    try:
                        # ✅ Handles cases like "03-Sep-2025"
                        dt = datetime.strptime(raw_date.strip(), "%d/%b/%Y")
                    except ValueError:
                        return raw_date  # return original if parsing fails
            return dt.strftime("%m-%d-%Y")

        # Assign formatted dates
        if date_ranges:
            start_raw = date_ranges[0]
            # end_raw = date_ranges[-1]

            formatted_start = format_date(start_raw)
            # formatted_end = format_date(end_raw)

            #claims_json["period_start_date"] = formatted_start
            trns_json["check_date"] = formatted_start

            #claims_json["period_end_date"] = formatted_end
    
            
      
        pattern_2=r"AMOUNT\s[*#.,::$]+([\d.,]+)"
        pattern_1=r"Total\s?Payment\s?Amount\s([\d,.$-]+)\s?.*?\sReason\s?Code"
       
        match = re.search(pattern_2, text, re.MULTILINE)
        if not match:
            match = re.search(pattern_1, text, re.MULTILINE)
        
        if match:
            trns_json["check_amount"] = normalize( match[1].replace(")",""))
            
   
    
    ########################################################################################################################
            
   
        
        if trns_json["check_amount"]=="":
            trns_json["check_amount"]="0.00"
            
        # if trns_json["check_amount"]=="0,00":
        #     trns_json["check_amount"]="0.00"
           
           
        pattern=r"NPI[:;.,]?\s([\w]+)"
        pattern_1=r"NPI.*\s([\d]+)"
        match = re.search(pattern, text, re.MULTILINE)
        if not match:
            match = re.search(pattern_1, text, re.MULTILINE)
        if match:
           trns_json["Default_npi"] = match.group(1).replace(",","")



        pattern=r"Check\s?[#;:.,]+\s?([\w]+)"
        match = re.search(pattern, text, re.MULTILINE)
        if match:
           trns_json["check_number"] = match.group(1).replace("EFT","")
      
       
    
       # pattern=r"ALLOW\s?PAY\s(.*)"
        pattern=r"(.*)\sPlan\s?Name"
        match = re.search(pattern, text, re.MULTILINE)
       
        if match:
                trns_json["payee_name"] = match.group(1).upper().replace("-","").replace(",","").replace(".","").replace("#","").replace("$","").replace("&","AND").strip()
          
                
        pattern_1=r"(.*)\s(.*)\s(\w{2})\s([\d.,-]+)\sEmployee"   
        pattern_2=r'Plan\s?Name.*\s(.*)'    
        match = re.search(pattern_1, text, re.MULTILINE)
        if not match:
            match = re.search(pattern_2, text, re.MULTILINE) 
        if match:
                trns_json["payee_address"] = match.group(1).upper().replace(",","").replace(".","").replace(":","").replace("#","").replace("POI","PO").replace("POD","PO").strip()
                
   
        pattern=r"(.*)\s(\w{2})\s([\d.,-]+)\sEmployee"
        pattern_2=r"(.*)\s(\w{2})\s([\d.,-]+)\s.*\sDate\s?Paid"
    
        match = re.search(pattern, text, re.MULTILINE) 
        if not match:
            match = re.search(pattern_2, text, re.MULTILINE)
            
        if match:
                #trns_json["payee_address"] = match.group(1).upper().replace(",","").replace(".","")
                trns_json["payee_city"] = match.group(1).upper().replace(",","").replace(".","").replace("C\u00c9DAR","CEDAR").replace(":","").strip()
                trns_json["payee_state"] = match.group(2).upper().replace(".","").replace(",","").replace(".","").replace(":","").replace("1","").strip()
                trns_json["payee_zip_code"] = match.group(3).replace("-","").replace(",","").replace(".","").replace(":","").strip()
                
                
                
        #pattern=r"(.*)\s(.*)\s(.*)\s(\w{2})\s([\d-]+)"
        # pattern=r"(CNA)"
        # match = re.search(pattern, text, re.MULTILINE)  
        # if match:
        #         trns_json["payer_name"] = match.group(1).upper().replace(",","").replace(".","").replace(":","")
              
        # else:
        trns_json["payer_name"] ="S AND S HEALTHCARE STRATEGIES"     
       
        trns_json["default_payer_name"] = "S AND S HEALTHCARE STRATEGIES"
            
                
           
    
        # pattern=r"(11.*)\s?.*?\s(.*)\s(\w{2,})\s([\d.,-]+)$"
        # match = re.search(pattern, text, re.MULTILINE)
        # if match:
        trns_json["payer_address"] = "PO BOX 46511"
        
       # trns_json["payer_address"] = "201 DOLSON AVE SUITE A"
          
      
        # pattern=r"11.*\s?.*?\s(.*)\s(\w{2,})\s([\d.,-]+)$" 
        # match = re.search(pattern, text, re.MULTILINE)   
        # if match:
        #         #trns_json["payee_address"] = match.group(1).upper().replace(",","").replace(".","")
        #         trns_json["payer_city"] = match.group(1).upper().replace(",","").replace(".","").replace(":","")    
        #         trns_json["payer_state"] = match.group(2).upper().replace(".","").replace(",","").replace(".","").replace(":","").replace("MAINE","ME")  
        #         trns_json["payer_zip_code"] = match.group(3).replace("-","").replace(",","").replace(".","").replace(":","").replace("C","0")
        
        
      
        trns_json["payer_city"] = "CINCINNATI"
        trns_json["payer_state"] = "OH"
        trns_json["payer_zip_code"] = "45246"
        
        
       
        
       
                
        

     
            
        payment = trns_json["check_amount"]
        if payment != "0.00" and "Authorized" in text:
            trns_json["payment_method"] = "CHK"
            trns_json["check_page_no"] = "1"
        elif payment != "0.00" in text:
            trns_json["payment_method"] = "EFT/ACH"
            trns_json["check_page_no"] = ""
        else:
            trns_json["payment_method"] = "NON"
            trns_json["check_page_no"] = ""
       
        # print(trns_json)
                    
    except Exception as er:
        print(er)
    return trns_json


def extract_claims(text,trans,excel_list_path):
    claim_data = []
    cpt_data = []
    
         


    pattern=r"Claim\s?#[\s\S]+?Column\s?Totals"
   
    claims = re.findall(pattern, text, re.MULTILINE) 
  
    if claims:
        for claim in claims:
            claims_json = { 
                        "Patient_act_no": "",
                        "claim_id": "",
                        "Payer_claim": "",
                        "Ins": "New",
                        "MA": "",
                        "Ins_Value": "S S HEALTH",
                        "payer_account_number": "",
                        "period_start_date": "",
                        "period_end_date": "",
                        "status_code": "",
                        "patient_first_name": "",
                        "patient_middle_name": "",
                        "patient_last_name": "",
                        "patient_identifier": "",
                        "subscriber_first_name": "",
                        "subscriber_middle_name": "",
                        "subscriber_last_name": "",
                        "subscriber_identifier": "",
                        "rendering_provider_first_name": "",
                        "rendering_provider_last_name": "",
                        "rendering_provider_identifier": "",
                        "cpt_data": ""
                    }
          

            
            

     
  ######################################################################################################################################
            patient_name = None
            match = re.search(r"Patient[;:.,]\s(.*)", claim, re.IGNORECASE)
           
            if match:
                patient_name = match.group(1).strip()
                first, middle, last = extract_name_parts(patient_name)
                claims_json["patient_first_name"] = first
                claims_json["patient_last_name"] = last
                claims_json["patient_middle_name"] = middle
                
                # claims_json["subscriber_first_name"] = first
                # claims_json["subscriber_middle_name"] = middle
                # claims_json["subscriber_last_name"] = last
                
                
           
  
  
  
  ###################################################################################################################################
  
                              
                              
            pattern = r"Patient\s?Acct[;:]?\s?[#:;]+\s?([\w]+)"   
            match = re.search(pattern, claim, re.MULTILINE)
           
            if match:
                claims_json["Patient_act_no"]=match.group(1).strip().upper().replace(",", "").replace(".", "")
            
            if claims_json["Patient_act_no"]=="":
                claims_json["Patient_act_no"]="0"
            
            
            pattern = r"Claim\s?[#:;]+\s([$\w]+)"  
            match = re.search(pattern, claim, re.MULTILINE)    
           
            if match:
                claims_json["Payer_claim"]=match.group(1).strip().upper().replace(",", "").replace(".", "").replace(":","").replace(";","").replace("$","S")
                
           
            
   
                
            # pattern = r"Provider\s?\s?[#:;.,]+\s?([\w]+)$" 
            # match = re.search(pattern, claim, re.MULTILINE)
           
            # if match:
            #     patient_id = match.group(1).strip().upper().replace(",", "").replace(".", "").replace("(", "").replace(")", "")
            claims_json["patient_identifier"] ="999999999"
               
                
                
       
                


    
            cpt_data = []
            cpt=r".*-\d{1,2}/\d{1,3}/\d{1,4}[\s\S]+?(?=.*-\d{1,2}/\d{1,3}/\d{1,4}|Column\s?Totals)"
          
            matches = re.findall(cpt,claim,re.MULTILINE)

            if matches:
                for match1 in matches:
    
                 
                    cpt_json={
                        "Select": "",
                        "From Date": "",
                        "To Date": "",
                        "CPT": "",
                        "MO1": "",
                        "MO2": "",
                        "Rev Code": "",
                        "Units": "",
                        "Billed": "",
                        "Allowed": "",
                        "Discount": "",
                        "Deductible": "",
                        "CoIns": "",
                        "CoPay": "",
                        "PatRes": "",
                        "Adj": "",
                        "Grp Code": "",
                        "RC": "",
                        "RMK": "",
                        "COB": "",
                        "Paid": "",
                        "Balance": "",
                        "Multi": []
                        }
                    
                    pattern = r"-(\d{1,2}/?\d{1,2}/?\d{1,4})"
                    match = re.search(pattern, match1, re.MULTILINE)

                    if match:
                        from_raw = match.group(1).replace(".", "").replace(",", "").strip()

                        # Normalize both dates
                        def normalize_date(date_str):
                            try:
                                parts = date_str.split('/')
                                if len(parts) != 2:
                                    return date_str  # fallback

                                month = parts[0]
                                rest = parts[1]

                                # Case: MM/DDYYYY (e.g., 12/232024 -> 12/23/2024)
                                if len(rest) == 6 or len(rest) == 7:
                                    day = rest[:2]
                                    year = rest[2:]
                                    year = year.zfill(4)
                                    return f"{month}/{day}/{year}"

                                # Case: 13125 (5 digits)
                                if len(rest) == 5:
                                    day = rest[:2]
                                    year_suffix = rest[2:]
                                    year = f"20{year_suffix.zfill(2)}"
                                    return f"{month}/{day}/{year}"

                                # Case: 1325 (4 digits)
                                if len(rest) == 4:
                                    day = rest[:2]
                                    year_suffix = rest[2:]
                                    year = f"20{year_suffix.zfill(2)}"
                                    return f"{month}/{day}/{year}"

                                # Case: 131 (3 digits)
                                if len(rest) == 3:
                                    day = rest[:2]
                                    year_suffix = rest[2:]
                                    year = f"20{year_suffix.zfill(2)}"
                                    return f"{month}/{day}/{year}"

                                # Already in valid MM/DD or MM/DD/YYYY
                                return date_str

                            except Exception:
                                return date_str  # fallback on failure

                        from_date_str = normalize_date(from_raw)

                        try:
                            from_date = parse(from_date_str).strftime("%m-%d-%Y")
                        except Exception:
                            from_date = from_date_str

                        cpt_json["From Date"] = from_date
                        cpt_json["To Date"] = from_date
                        claims_json["period_start_date"] = from_date
                        claims_json["period_end_date"] = from_date

                        
                    
                 
                        
                        
                    RC_code=""
                    
                    pattern=r"(D6DEG)"
                    pattern_1=r"(PKG)"
                    pattern_2=r"\s(R2)\s"
                    
                    
                    match=re.search(pattern, match1,re.MULTILINE)
                    if not match:
                        match=re.search(pattern_1, match1,re.MULTILINE)
                    if not match:
                        match=re.search(pattern_2, match1,re.MULTILINE)
                    
            
                    if match: 
                        RC_code= match[1] 
                        
                        
                     
                        
                        
                    cob_amount=""
                    pattern=r"\s(23)\s?="
                    pattern_1=r"\s(23)\s?E"
                    pattern_2=r"\s(WI)\s"
        
                    match=re.search(pattern, match1,re.MULTILINE)
                    if not match:
                        match=re.search(pattern_1, match1,re.MULTILINE)
                    if not match:
                        match=re.search(pattern_2, match1,re.MULTILINE)
                    if match: 
                        cob_amount= match[1] 
                        
                        
                        
                        

                          
                    pattern=r"\s\w{4,5}\s\$([$\d.,:;$()-]+\s?\d?\d?)\s\$([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s[\s\S]+?\$([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s?\w?\s([$\d.,:;$()-]+)"
                    pattern_1=r"\s\$([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s[\s\S]+?\$([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s?\w?\s([$\d.,:;$()-]+)"
                    match=re.search(pattern, match1,re.MULTILINE)
                    if not match:
                        match=re.search(pattern_1, match1,re.MULTILINE)    
                    if match: 
                        cpt_json["Billed"]=normalize( match[1].replace("(","-").replace(")","")) 
                        cpt_json["Allowed"]=normalize( match[4].replace("(","-").replace(")","")) 
                        cpt_json["Paid"]=normalize( match[10].replace("(","-").replace(")","")) 
                        cpt_json["CoPay"]=normalize( match[7].replace("(","-").replace(")",""))
                        cpt_json["Deductible"]=normalize( match[6].replace("(","-").replace(")","")) 
                        cpt_json["CoIns"]=normalize( match[8].replace("(","-").replace(")","")) 
                        
                       # cpt_json["Adj"]=normalize( match[9].replace("(","-").replace(")","")) 
                        
                        
                         
                        
                        
                   
                                       
                    pattern = r"\s(\w{4,5})\s"
                    match = re.search(pattern, match1, re.MULTILINE)
                    if match:
                        code = match[1].replace(',', "").replace('-', "").upper()

                        if code and len(code) == 5:
                            # ✅ If exactly 5, treat as CPT
                            cpt_json["CPT"] = code
                        elif code and len(code) <= 5:
                            # ✅ Otherwise it's Rev Code
                            if len(code) == 3:
                                code = code.zfill(4)  # Add 0 padding if 3 digits
                            cpt_json["Rev Code"] = code
                            
                
                            
                    # pattern_2=r"\s(\w?\w?)\s([$\d.,:;$()-]+)\s([\d.,:;$()-]+)\s([\d.,:;$()-]+)"
                    # match = re.search(pattern_2, match1, re.MULTILINE)
                    # if match: 
                    #     cpt_json["MO1"]=match[1].replace("(","-").replace(")","").replace("TO","")
                        

                    if cpt_json["Allowed"] not in ["","0.00"]:
                        try:
                            billed_amount = float(str(cpt_json["Billed"]).replace(",", ""))
                            allowed_amount = float(str(cpt_json["Allowed"]).replace(",", ""))
                            discount_amount = billed_amount - allowed_amount
                            cpt_json["Discount"] = "{:.2f}".format(discount_amount)  # Format to two decimal places
                        except ValueError:
                            print("Error: Could not convert Billed or Allowed to float for Discount calculation.")
                            
                    
                    if cpt_json["Discount"]=="":
                        cpt_json["Discount"]="0.00"
                        
                    if cpt_json["Discount"]in ["","0.00"]:    
                        pattern=r"-\d{1,2}/\d{1,2}/\d{1,4}.*\s\$([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s[\s\S]+?\$([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s([$\d.,:;$()-]+)\s?\w?\s([$\d.,:;$()-]+)"
                        match=re.search(pattern, match1,re.MULTILINE)    
                        if match: 
                            cpt_json["Adj"]=normalize( match[9].replace("(","-").replace(")","")) 
                            
                    
                            
                            
                    
                    if cob_amount is not None and "23" in cob_amount:
                        paid_str = (cpt_json.get("Paid", "0") or "0").replace(',', '').strip()
                        billed_str = (cpt_json.get("Billed", "0") or "0").replace(',', '').strip()

                        # Safe conversion to float
                        try:
                            paid = float(paid_str)
                        except ValueError:
                            paid = 0.0

                        try:
                            billed = float(billed_str)
                        except ValueError:
                            billed = 0.0

                        cob = abs(paid - billed)  # Always positive
                        cpt_json["COB"] = f"{cob:.2f}" # Always positive
      
                  
                   
                                
                    try:        
                
                        if cpt_json["Allowed"] in ["", "0.00"]  and cpt_json["COB"] in ["", "0.00"]:
                            
                            allowed_amount = float(cpt_json.get("Allowed", "0.00").replace(',', '') or "0.00")
                            billed_amount = float(cpt_json.get("Billed", "0.00").replace(',', '') or "0.00")

                            if allowed_amount == 0.00:
                                adj_amount = float(cpt_json.get("Adj", "0.00").replace(',', '') or "0.00")
                                adj_amount += billed_amount
                                cpt_json["Adj"] = "{:.2f}".format(adj_amount)
                    except ValueError:
                        print("lskls")
                        
                        
                        
                   
                        
                     
    
                                    
                                 
                    # Convert values safely
                    copay_amount = float(cpt_json["CoPay"].replace(",", "")) if cpt_json["CoPay"] else 0.00
                    co_ins = float(cpt_json["CoIns"].replace(",", "")) if cpt_json["CoIns"] else 0.00
                    deductible_amount = float(cpt_json["Deductible"].replace(",", "")) if cpt_json["Deductible"] else 0.00

                    # Calculate Patient Responsibility
                    pat_res = copay_amount + co_ins + deductible_amount

                    # Store PatRes exactly as calculated (positive or negative)
                    cpt_json["PatRes"] = "{:.2f}".format(pat_res)

                        
                        
 ###################################################     CHANGING THE SIGHN OF COB AMOUNT  #############################################################                       
                   # Safe numeric conversion
                    def to_float(value):
                        try:
                            value = str(value).replace(",", "").strip()
                            return float(value) if value not in ["", None] else 0.0
                        except:
                            return 0.0

                    billed_value = to_float(cpt_json.get("Billed", "0"))
                    cob_value = to_float(cpt_json.get("COB", "0"))

                    # If billed is negative → COB must also be negative
                    if billed_value < 0:
                        cob_value = -abs(cob_value)

                    # Update back
                    cpt_json["Billed"] = f"{billed_value:.2f}"
                    cpt_json["COB"] = f"{cob_value:.2f}"
                    
                    if cpt_json["COB"] == "-0.00":
                        cpt_json["COB"] = ""


  ##########################################################################################################################################                      
                    def process_claims(cpt_json):
                        
                        if cpt_json.get("Adj") not in [""] and  cpt_json.get("PatRes")=="0.00":
    
                            # Normalize CoPay, Coins, and Deductible values to ensure valid numeric comparisons
                            copay_value = float(cpt_json.get("CoPay", "0.00").strip() or "0.00")
                            coins_value = float(cpt_json.get("Coins", "0.00").strip() or "0.00")
                            deductible_value = float(cpt_json.get("Deductible", "0.00").strip() or "0.00")
                            if (
                                copay_value == 0.00 and
                                coins_value == 0.00 and
                                deductible_value == 0.00
                            ):
                                
                                cpt_json["RC"] = ""
                                cpt_json["RMK"] = ""
                                cpt_json["Grp Code"] = ""
                         
                                                            
                            if RC_code is not None and "D6DEG" in RC_code:
                                cpt_json["RC"] = "96"
                                cpt_json["Grp Code"] = "PR"
                                cpt_json["RMK"] = "N130" 
                                
                            if RC_code is not None and "PKG" in RC_code:
                                cpt_json["RC"] = "97"
                                cpt_json["Grp Code"] = "CO"
                                cpt_json["RMK"] = "M15"  

                            if RC_code is not None and "R2" in RC_code:
                                cpt_json["RC"] = "119"
                                cpt_json["Grp Code"] = "CO"
                                cpt_json["RMK"] = "" 
                                    
                            

                            
                                
                           
                                
                         
                        
                        if cpt_json["RC"] != "":
                            try:
                                # Load Excel data
                                excel_data = pd.ExcelFile(excel_list_path)
                                rc_sheet = excel_data.parse("RC")
                                rmk_sheet = excel_data.parse("RMK")

                                # Clean up column names
                                rc_sheet.columns = rc_sheet.columns.str.strip()
                                rmk_sheet.columns = rmk_sheet.columns.str.strip()

                            except FileNotFoundError:
                                print(f"Error: Excel file not found at {excel_list_path}")
                                rc_sheet = None
                                rmk_sheet = None
                            except ValueError as e:
                                print(f"Error reading Excel file: {e}")
                                rc_sheet = None
                                rmk_sheet = None

                            # Load mappings from RC and RMK sheets
                            def load_mapping_df(df, column_name):
                                mapping = {}
                                if df is not None and column_name in df.columns:
                                    for row in df.to_dict(orient='records'):
                                        val = row.get(column_name)
                                        if val and isinstance(val, str) and "-" in val:
                                            parts = val.split("-")
                                            if len(parts) == 2:
                                                mapping[parts[0].strip()] = parts[1].strip()
                                return mapping

                            # Map RC and RMK codes from the sheets
                          #  rc_mapping = load_mapping_df(rc_sheet, "RC Code") if rc_sheet is not None else {}
                            rmk_mapping = load_mapping_df(rmk_sheet, "RMK Code") if rmk_sheet is not None else {}

                            def replace_code(code, mapping):
                                if code and isinstance(code, str) and code in mapping:
                                    return f"{code}-{mapping[code]}"
                                else:
                                    return code  # Ensure original code is returned if no mapping

                            def get_rc_row_from_excel(df, rc_code):
                                if df is not None and "RC Code" in df.columns:
                                    for index, row in df.iterrows():
                                        rc_code_excel = str(row["RC Code"]).split("-")[0].strip()  # Extract code before hyphen
                                        if rc_code_excel == rc_code:
                                            return row.to_dict()  # Return the entire row as a dictionary
                                return None  # Return None if no match is found

                            # Look up RC row in the RC sheet
                            rc_excel_row = get_rc_row_from_excel(rc_sheet, cpt_json["RC"])

                            if rc_excel_row:
                                cpt_json["RC"] = rc_excel_row.get("RC Code")  # Changed line - extracts "RC Code" value

                            # Process RMK (Replace RMK code with mapping)
                            if cpt_json["RMK"]:
                                cpt_json["RMK"] = replace_code(cpt_json["RMK"], rmk_mapping)

                            # If RC is "97", clear RMK
                            original_rc_code = cpt_json["RC"]
                            if original_rc_code == "97":
                                cpt_json["RMK"] = ""

                            # Apply RMK mapping again if RMK exists
                            if cpt_json.get("RMK") is not None:
                                cpt_json["RMK"] = replace_code(cpt_json["RMK"], rmk_mapping)

                        return cpt_json
                    cpt_json = process_claims(cpt_json)    
                    
#--------------------------------------RC----------------------------------------------------------------------------

                    if cpt_json["Billed"] != "0.00":
                        cpt_data.append(cpt_json)
                    
                    
                    
                    if cpt_json["COB"] != "0.00" and cpt_json["COB"] != "":
                        cpt_json["Select"] = "COB"
                    elif cpt_json["Billed"] == "0.00":
                        cpt_json["Select"] = "Denied"
                    elif cpt_json["Billed"] == cpt_json["Discount"]:
                        cpt_json["Select"] = "Paid"
                    elif cpt_json["Paid"] != "0.00":
                        cpt_json["Select"] = "Paid"
                    elif cpt_json["Paid"] == "0.00" and cpt_json["PatRes"] != "0.00":
                        cpt_json["Select"] = "Paid"
                    else:
                        cpt_json["Select"] = "Denied"
 
                    for key, value in cpt_json.items():
                        if value == "0.00" and key != "Paid" and key != "PatRes" and key != "Billed"and key != "Discount":
                            cpt_json[key] = ""
 
                    if cpt_json["Billed"] == "0.00":
                        cpt_json["Adj"] = "0.00"
                        
##########################################################################################################################################
                    
                   
                    

                    
                    any_paid = any(entry.get("Select") == "Paid" for entry in cpt_data)
                    any_negative_billed = any("-" in str(entry.get("Billed", "")) for entry in cpt_data)
                    any_cob = any(entry.get("Select") == "COB" for entry in cpt_data)
                    all_denial = all(entry.get("Select") == "Denied" for entry in cpt_data)

                    # Determine the final status code based on the priority
                    if any_negative_billed:
                        claims_json["status_code"] = "22-Reversal of Previous Payment"
                    elif any_cob:
                        claims_json["status_code"] = "2-Processed as Secondary"
                    elif any_paid and cpt_json.get("Paid"):  # cpt_json should be defined earlier
                        claims_json["status_code"] = "1-Processed as Primary"
                    elif all_denial:
                        claims_json["status_code"] = "4-Denied"
                    else:
                        claims_json["status_code"] = "22-Reversal of Previous Payment"
        
        
                    if claims_json['status_code'] == "1-Processed as Primary":
                        claims_json["Ins"] = "New"
                    elif claims_json['status_code'] == "2-Processed as Secondary":
                        claims_json["Ins"] = "New"
                    else:
                        claims_json["Ins"] = "New"
                        
                        
        #    claims_json["cpt_data"]=cpt_data
            
            claims_json["cpt_data"]=cpt_data
            claim_data.append(claims_json)
            
    return claim_data
    
def main():
    # Your file paths
    pdf_path = r"D:\Droidal Project  File 1\S AND S HEALTHCARE STRATEGIES\pdf_file\480648.pdf"
   # image_folder_path = r"C:\Users\Praveen.r\Desktop\Droidal Project  File 1\Florida_TEmplate(22)"
    output_text_file = r"D:\Droidal Project  File 1\S AND S HEALTHCARE STRATEGIES\chat_text\452142.txt"
    excel_list_path = r"D:\old_apps_\Code_list 1.xlsx"
    save_rotated_images = False 

    ######################################################################################################
    
    # process_pdf(pdf_path, output_text_file,  save_rotated=save_rotated_images)

    ######################################################################################################  
    
    # pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    
    with open(output_text_file, "r", encoding="utf-8") as file:
        text = file.read()

    # Extract transactions
    trans = extract_transtactions(text, pdf_path)

    # Extract claims
    claims = extract_claims(text,trans, excel_list_path)

    # Add claims to transactions
    trans["claims_data"] = claims

    # Final JSON structure
    final_json = {
        "job_filename": "",
        "job_filepath": "",
        "job_id": "",
        "client_name": "",
        "all_transaction_data": [],
        "exception_data": [
            {
                "From Page": "",
                "To Page": "",
                "Exception": "",
                "Remarks": "",
                "Check": "",
                "Amount": ""
            }
        ],
        "clientdatajson": [
            {
                "clientid": "",
                "clientname": "",
                "clienttin": "",
                "clientnip": "",
                "clientzipcode": "",
                "client_address": "",
                "client_city": "",
                "client_state": "",
                "client_country": "",
                "client_documenttype": "",
                "tat_client": "",
                "internal_tat": "",
                "inbound_serverip": "",
                "inbound_username": "",
                "inbound_password": "",
                "inbound_port": "",
                "inbound_filepath": "",
                "inbound_timeoutsettings": "",
                "outbound_serverip": "",
                "outbound_username": "",
                "outbound_password": "",
                "outbound_port": "",
                "outbound_filepath": "",
                "outbound_timeoutsettings": "",
                "file_processing": "",
                "schedule_startdate": "",
                "schedule_frequency": "",
                "schedule_interval": "",
                "patient_first_name": "",
                "patient_middle_name": "",
                "patient_last_name": "",
                "claim_check_number": "",
                "claim_npi_id": "",
                "claim_tax_id": "",
                "rendering_npi_id": "",
                "rendering_first_name": "",
                "rendering_last_name": "",
                "service_from_date": "",
                "service_to_date": "",
                "service_cpt": "",
                "inbound_outbound_filepath": "",
                "outbound_inbound_filepath": "",
                "file_processing_csv": ""
            }
        ]
    }

    transaction_data = {
        "transaction_data": trans
    }

    final_json["all_transaction_data"].append(transaction_data)

    # Save final JSON
    filepath = r"D:\Droidal Project  File 1\S AND S HEALTHCARE STRATEGIES\final.json"
    with open(filepath, "w") as json_file:
        json.dump(final_json, json_file, indent=4)

# Run main function
if __name__ == "__main__":
    main()
