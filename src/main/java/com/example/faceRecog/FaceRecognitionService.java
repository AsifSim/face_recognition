//package com.example.faceRecog;
//
//import org.opencv.core.*;
////import org.opencv.imgcodecs.Imgcodecs;
//import org.opencv.imgproc.Imgproc;
//import org.opencv.videoio.VideoCapture;
//import org.opencv.objdetect.CascadeClassifier;
//import org.springframework.stereotype.Service;
//import org.opencv.highgui.HighGui;
////import org.opencv.face.LBPHFaceRecognizer;
//
//import jakarta.annotation.PostConstruct;
//
//import java.io.File;
//import java.util.ArrayList;
//import java.util.HashMap;
//import java.util.List;
//import java.util.Map;
//
//@Service
//public class FaceRecognitionService {
//
//    @PostConstruct
//    public void startAgent() {
//
//        System.out.println("Starting Face Recognition Agent");
//
//        CascadeClassifier faceDetector =
//                new CascadeClassifier("src/main/resources/haarcascade_frontalface_alt.xml");
//
//        VideoCapture camera = new VideoCapture(0);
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
//                    System.out.println(
//                            "Face detected at x=" + rect.x +
//                                    " y=" + rect.y +
//                                    " width=" + rect.width +
//                                    " height=" + rect.height
//                    );
//
//                    Imgproc.rectangle(
//                            frame,
//                            new Point(rect.x, rect.y),
//                            new Point(rect.x + rect.width, rect.y + rect.height),
//                            new Scalar(0, 255, 0)
//                    );
//                }
//                HighGui.imshow("Face Detection", frame);
//                HighGui.waitKey(1);
//            }
//        }
//    }
//}


package com.example.faceRecog;

import jakarta.annotation.PostConstruct;
import org.opencv.core.*;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Net;
import org.opencv.highgui.HighGui;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;
import org.opencv.videoio.VideoCapture;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import java.io.File;
import java.util.*;

@Service
public class FaceRecognitionService {

    private static final Logger logger =
            LoggerFactory.getLogger(FaceRecognitionService.class);

    @PostConstruct
    public void startAgent() {

        logger.info("Entering startAgent()");
        logger.debug("Initializing FaceNet embedder");

        try {

            String modelPath = new File(
                    Objects.requireNonNull(
                            getClass().getClassLoader()
                                    .getResource("model/nn4.small2.v1.t7")
                    ).getFile()
            ).getAbsolutePath();

            Net embedder = Dnn.readNetFromTorch(modelPath);

//            Net embedder = Dnn.readNetFromTorch(
//                    "src/main/resources/model/openface_nn4.small2.v1.t7");
//            logger.debug("FaceNet model loaded");

            Map<String, List<Mat>> knownEmbeddings = new HashMap<>();
            logger.debug("Created knownEmbeddings map");

            File folder = new File("faces");
            logger.debug("Faces folder path: {}", folder.getAbsolutePath());

            for (File person : Objects.requireNonNull(folder.listFiles())) {

                logger.debug("Processing person folder: {}", person.getName());

                List<Mat> personEmbeddings = new ArrayList<>();
                logger.debug("Created embedding list for person");

                for (File img : Objects.requireNonNull(person.listFiles())) {

                    logger.debug("Reading image: {}", img.getName());

                    Mat image = Imgcodecs.imread(img.getAbsolutePath());
                    logger.debug("Image loaded");

                    Imgproc.cvtColor(image, image, Imgproc.COLOR_BGR2RGB);
                    logger.debug("Converted BGR to RGB");

                    Imgproc.resize(image, image, new Size(96,96));
                    logger.debug("Resized image to 96x96");

                    Mat blob = Dnn.blobFromImage(
                            image,
                            1.0/255,
                            new Size(96,96),
                            new Scalar(0,0,0),
                            true,
                            false);
                    logger.debug("Created blob for FaceNet");

                    embedder.setInput(blob);
                    logger.debug("Set input to FaceNet");

                    Mat embedding = embedder.forward();
                    logger.debug("Generated embedding");

                    personEmbeddings.add(embedding);
                    logger.debug("Added embedding to list");
                }

                knownEmbeddings.put(person.getName(), personEmbeddings);
                logger.debug("Stored embeddings for person {}", person.getName());
            }

            logger.info("Completed loading all face embeddings");

            CascadeClassifier faceDetector =
                    new CascadeClassifier("src/main/resources/haarcascade_frontalface_alt.xml");
            logger.debug("Loaded Haar cascade detector");

            VideoCapture camera = new VideoCapture(0);
            logger.debug("Initialized camera");

            Mat frame = new Mat();
            logger.debug("Created frame Mat object");

            logger.info("Starting camera loop");

            while (true) {

                if (camera.read(frame)) {

                    logger.debug("Captured frame from camera");

                    MatOfRect faceDetections = new MatOfRect();
                    logger.debug("Created face detection container");

                    faceDetector.detectMultiScale(frame, faceDetections);
                    logger.debug("Detected faces");

                    for (Rect rect : faceDetections.toArray()) {

                        logger.debug("Processing detected face");

                        Imgproc.rectangle(
                                frame,
                                new Point(rect.x, rect.y),
                                new Point(rect.x + rect.width, rect.y + rect.height),
                                new Scalar(0,255,0));
                        logger.debug("Drew rectangle around face");

                        Mat face = new Mat(frame, rect);
                        logger.debug("Extracted face region");

                        Imgproc.cvtColor(face, face, Imgproc.COLOR_BGR2RGB);
                        logger.debug("Converted face to RGB");

                        Imgproc.resize(face, face, new Size(96,96));
                        logger.debug("Resized face to 96x96");

                        Mat blob = Dnn.blobFromImage(
                                face,
                                1.0/255,
                                new Size(96,96),
                                new Scalar(0,0,0),
                                true,
                                false);
                        logger.debug("Created blob from detected face");

                        embedder.setInput(blob);
                        logger.debug("Set FaceNet input");

                        Mat embedding = embedder.forward();
                        logger.debug("Generated face embedding");

                        String bestMatch = "Unknown";
                        double bestScore = -1;

                        logger.debug("Starting embedding comparison");

                        for (Map.Entry<String, List<Mat>> entry : knownEmbeddings.entrySet()) {

                            for (Mat known : entry.getValue()) {

                                double score = cosineDistance(embedding, known);
                                logger.debug("Calculated cosine similarity: {}", score);

                                if (score > bestScore) {

                                    bestScore = score;
                                    bestMatch = entry.getKey();

                                    logger.debug("New best match found: {}", bestMatch);
                                }
                            }
                        }

                        if (bestScore < 0.6) {

                            bestMatch = "Unknown";
                            logger.debug("Confidence below threshold, marked Unknown");
                        }

                        logger.info("Detected person: {} with score {}", bestMatch, bestScore);

                        Imgproc.putText(
                                frame,
                                bestMatch,
                                new Point(rect.x, rect.y - 10),
                                Imgproc.FONT_HERSHEY_SIMPLEX,
                                1,
                                new Scalar(0,255,0));
                        logger.debug("Rendered name on frame");
                    }

                    HighGui.imshow("Face Recognition", frame);
                    logger.debug("Displayed frame window");

                    HighGui.waitKey(1);
                    logger.debug("Processed GUI frame wait");
                }
            }

        } catch (Exception e) {

            logger.warn("Exception in startAgent() : {}", e.getMessage(), e);
        }

        logger.info("Exiting startAgent()");
    }


    private double cosineDistance(Mat a, Mat b) {

        logger.info("Entering cosineDistance()");
        logger.debug("Computing dot product");

        double dot = a.dot(b);
        logger.debug("Dot product computed");

        double normA = Core.norm(a);
        logger.debug("Computed normA");

        double normB = Core.norm(b);
        logger.debug("Computed normB");

        double result = dot / (normA * normB);
        logger.debug("Computed cosine similarity");

        logger.info("Exiting cosineDistance()");
        return result;
    }
}