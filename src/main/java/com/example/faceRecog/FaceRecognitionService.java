package com.example.faceRecog;

import org.opencv.core.*;
//import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;
import org.opencv.objdetect.CascadeClassifier;
import org.springframework.stereotype.Service;
import org.opencv.highgui.HighGui;
//import org.opencv.face.LBPHFaceRecognizer;

import jakarta.annotation.PostConstruct;

import java.io.File;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Service
public class FaceRecognitionService {

    @PostConstruct
    public void startAgent() {

        System.out.println("Starting Face Recognition Agent");

        CascadeClassifier faceDetector =
                new CascadeClassifier("src/main/resources/haarcascade_frontalface_alt.xml");

        VideoCapture camera = new VideoCapture(0);

        Mat frame = new Mat();

        while (true) {

            if (camera.read(frame)) {

                MatOfRect faceDetections = new MatOfRect();

                faceDetector.detectMultiScale(frame, faceDetections);

                for (Rect rect : faceDetections.toArray()) {

                    System.out.println(
                            "Face detected at x=" + rect.x +
                                    " y=" + rect.y +
                                    " width=" + rect.width +
                                    " height=" + rect.height
                    );

                    Imgproc.rectangle(
                            frame,
                            new Point(rect.x, rect.y),
                            new Point(rect.x + rect.width, rect.y + rect.height),
                            new Scalar(0, 255, 0)
                    );
                }
                HighGui.imshow("Face Detection", frame);
                HighGui.waitKey(1);
            }
        }
    }
//    public void startAgent() {
//
//        System.out.println("Starting Face Recognition Agent");
//
//        // ----------------------------
//        // Load Haar Cascade
//        // ----------------------------
//        CascadeClassifier faceDetector =
//                new CascadeClassifier("src/main/resources/haarcascade_frontalface_alt.xml");
//
//        if (faceDetector.empty()) {
//            throw new RuntimeException("Failed to load Haar Cascade classifier");
//        }
//
//        // ----------------------------
//        // Train Face Recognizer
//        // ----------------------------
//        LBPHFaceRecognizer recognizer = LBPHFaceRecognizer.create();
//
//        List<Mat> images = new ArrayList<>();
//        Mat labels = new Mat();
//
//        Map<Integer, String> labelMap = new HashMap<>();
//
//        File folder = new File("faces");
//
//        int label = 0;
//
//        for (File person : folder.listFiles()) {
//
//            labelMap.put(label, person.getName());
//
//            for (File image : person.listFiles()) {
//
//                Mat img = Imgcodecs.imread(
//                        image.getAbsolutePath(),
//                        Imgcodecs.IMREAD_GRAYSCALE
//                );
//
//                images.add(img);
//
//                labels.push_back(new MatOfInt(label));
//            }
//
//            label++;
//        }
//
//        recognizer.train(images, labels);
//
//        System.out.println("Training completed");
//
//        // ----------------------------
//        // Start Camera
//        // ----------------------------
//        VideoCapture camera = new VideoCapture(0);
//
//        if (!camera.isOpened()) {
//            throw new RuntimeException("Cannot open camera");
//        }
//
//        Mat frame = new Mat();
//
//        while (true) {
//
//            if (camera.read(frame)) {
//
//                MatOfRect faceDetections = new MatOfRect();
//
//                faceDetector.detectMultiScale(frame, faceDetections);
//
//                for (Rect rect : faceDetections.toArray()) {
//
//                    // Draw rectangle
//                    Imgproc.rectangle(
//                            frame,
//                            new Point(rect.x, rect.y),
//                            new Point(rect.x + rect.width, rect.y + rect.height),
//                            new Scalar(0, 255, 0)
//                    );
//
//                    // Extract face
//                    Mat face = new Mat(frame, rect);
//
//                    // Convert to grayscale
//                    Imgproc.cvtColor(face, face, Imgproc.COLOR_BGR2GRAY);
//
//                    // Predict
//                    int[] predictedLabel = new int[1];
//                    double[] confidence = new double[1];
//
//                    recognizer.predict(face, predictedLabel, confidence);
//
//                    String name = labelMap.get(predictedLabel[0]);
//
//                    if (confidence[0] > 80) {
//                        name = "Unknown";
//                    }
//
//                    System.out.println(
//                            "Detected: " + name +
//                                    " confidence: " + confidence[0]
//                    );
//
//                    // Write name on frame
//                    Imgproc.putText(
//                            frame,
//                            name,
//                            new Point(rect.x, rect.y - 10),
//                            Imgproc.FONT_HERSHEY_SIMPLEX,
//                            1.0,
//                            new Scalar(0, 255, 0)
//                    );
//                }
//
//                HighGui.imshow("Face Recognition", frame);
//                HighGui.waitKey(1);
//            }
//        }
//    }
}