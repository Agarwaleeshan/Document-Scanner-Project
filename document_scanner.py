import cv2
import numpy as np
# Use raw string to avoid backslash escape issues on Windows
original_document = cv2.imread(r"E:\College Docs\Masters DS - TU Dortmund\Part Time Job Prep\Document_Scan_project.png")
if original_document is None:
    raise FileNotFoundError("Image not found. Check the path to Document_Scan_project.png")

original_doc=cv2.resize(original_document, None, fx=0.3, fy=0.3) ##resizing the image to 30% height and width
cv2.imshow("Original", original_doc)
cv2.waitKey(0)
cv2.destroyAllWindows()

def get_processed_contours(original_doc):
    # Converting to Grayscale
    gray_doc = cv2.cvtColor(original_doc, cv2.COLOR_BGR2GRAY)
    
    # Bluring to reduce high-frequency noise
    blur_doc = cv2.GaussianBlur(gray_doc, (3, 3), 1)
    
    # Canny Edge Detection
    edged_doc = cv2.Canny(blur_doc, 50, 150)
    
    # FIXING BROKEN BOUNDARIES
    kernel = np.ones((5, 5), np.uint8)
    # Closing the gaps in the Canny lines
    refined_edges = cv2.morphologyEx(edged_doc, cv2.MORPH_CLOSE, kernel)
    
    # finding the contours on the REFINED edges
    contours, _ = cv2.findContours(refined_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    return contours

# Getting contours from the existing function
contours = get_processed_contours(original_doc)
print("Loaded:", original_document is not None)
print("Contours found:", len(contours))

# Sorting contours by area and grabing the largest one
doc_contour = np.array([])
contours = sorted(contours, key=cv2.contourArea, reverse=True)

for c in contours:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.015 * peri, True)
    if len(approx) == 4:
        doc_contour = approx
        break


def reorder(pts):
    pts = pts.reshape((4, 2))
    new_pts = np.zeros((4, 1, 2), dtype=np.int32)
    
    # Sum and Difference to find corners
    add = pts.sum(1)
    new_pts[0] = pts[np.argmin(add)]    # Top-Left (Smallest sum)
    new_pts[2] = pts[np.argmax(add)]    # Bottom-Right (Largest sum)
    
    diff = np.diff(pts, axis=1)
    new_pts[1] = pts[np.argmin(diff)]   # Top-Right (Smallest difference)
    new_pts[3] = pts[np.argmax(diff)]   # Bottom-Left (Largest difference)
    
    return new_pts


if doc_contour.size == 0 and len(contours) > 0:
    rect = cv2.minAreaRect(contours[0])
    box = cv2.boxPoints(rect)
    doc_contour = np.int0(box).reshape(4, 1, 2)

if doc_contour.size != 0:
    # Preparing points for transformation
    reordered_pts = reorder(doc_contour)
    
    # Defining the output dimensions (standard A4 or use image size)
    width, height = 800, 1000 
    pts1 = np.float32(reordered_pts)
    pts2 = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    
    # Getting transformation matrix and warping the image
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    warped_doc = cv2.warpPerspective(original_doc, matrix, (width, height))
    
    # Enhancing for OCR: grayscale + denoise + adaptive threshold + light cleanup
    warped_gray = cv2.cvtColor(warped_doc, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(warped_gray, 9, 75, 75)
    final_scan = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )
    kernel = np.ones((2, 2), np.uint8)
    final_scan = cv2.morphologyEx(final_scan, cv2.MORPH_OPEN, kernel)

    cv2.imshow("Warped Document", warped_doc)
    cv2.waitKey(0)
    cv2.imshow("Final Scan (OCR Ready)", final_scan)
    cv2.waitKey(0)
else:
    # Showing diagnostic views to understand why the document isn't detected
    gray_doc = cv2.cvtColor(original_doc, cv2.COLOR_BGR2GRAY)
    blur_doc = cv2.GaussianBlur(gray_doc, (5, 5), 1)
    edged_doc = cv2.Canny(blur_doc, 75, 200)
    kernel = np.ones((5, 5), np.uint8)
    refined_edges = cv2.morphologyEx(edged_doc, cv2.MORPH_CLOSE, kernel)
    cv2.imshow("Edges", edged_doc)
    cv2.waitKey(0)
    cv2.imshow("Refined Edges", refined_edges)
    cv2.waitKey(0)

