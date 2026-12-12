import cv2

image= cv2.imread("images/bottle.jpg")

if image is None:
    print("Failed to load the image.")

else:
    print("Image loaded successfully.")
    height, width, channels = image.shape

    print("width",width)
    print("height",height)
    print("channels",channels)

    center_x = width // 2
    center_y = height // 2

    print("Center X:",center_x)
    print("Center Y:",center_y)

    cv2.circle(image, (center_x,center_y), 10,( 0, 0, 255), -1)

    cv2.imshow("Image Center",image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
