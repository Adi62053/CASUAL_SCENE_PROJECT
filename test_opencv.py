import cv2

cap = cv2.VideoCapture('data/test/car with bike crash video 1 11 sec.mp4')
ret, frame = cap.read()
if ret:
    cv2.imshow('Test', frame)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Could not read frame")
cap.release()