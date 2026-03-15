package com.example.faceRecog;

import nu.pattern.OpenCV;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
//import org.springframework.boot.SpringApplication;
//import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.opencv.core.Core;
//import nu.pattern.OpenCV;


@SpringBootApplication
public class FaceRecogApplication {

	public static void main(String[] args) {

		System.setProperty("java.awt.headless", "false");
//		System.loadLibrary(Core.NATIVE_LIBRARY_NAME);

		nu.pattern.OpenCV.loadLocally();
//		OpenCV.loadLocallylly();


		SpringApplication.run(FaceRecogApplication.class, args);
	}
}
