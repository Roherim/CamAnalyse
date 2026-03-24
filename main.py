import cv2
import sys
import pandas


class VideoAnalyser:
    def __init__(self, path:str):
        self.cap = cv2.VideoCapture(path)
        self.success = False
        self.img = None

    def show_video(self):

        while True:
            self.success, self.img = self.cap.read()
            cv2.imshow('video', self.img)

            cv2.waitKey(1)
                





if __name__ == '__main__':
    path = sys.argv[1]
    analyser = VideoAnalyser(path)
    analyser.show_video()