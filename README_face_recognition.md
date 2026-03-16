
# Spring Boot Face Recognition (FaceNet + OpenCV)

Simple real-time face recognition using:

- Spring Boot
- OpenCV
- FaceNet embeddings (OpenCV DNN)
- Webcam

The application detects faces from the webcam and recognizes them using FaceNet embeddings compared against images stored in the `faces/` folder.

---

## Requirements
- Java 17+
- Maven
- Webcam

---

## Dependencies

Add to `pom.xml`:

```xml
<dependency>
    <groupId>org.openpnp</groupId>
    <artifactId>opencv</artifactId>
    <version>4.9.0-0</version>
</dependency>

<dependency>
    <groupId>nu.pattern</groupId>
    <artifactId>opencv</artifactId>
    <version>2.4.9-7</version>
</dependency>
```

---

## Download Required Files

FaceNet Model:
https://storage.cmusatyalab.org/openface-models/nn4.small2.v1.t7

Save to:
src/main/resources/model/openface_nn4.small2.v1.t7

Haar Cascade:
https://github.com/opencv/opencv/raw/master/data/haarcascades/haarcascade_frontalface_alt.xml

Save to:
src/main/resources/haarcascade_frontalface_alt.xml

---

## Folder Structure

faces/
 ├── asif/
 │   ├── 1.jpg
 │   └── 2.jpg
 └── john/
     ├── 1.jpg
     └── 2.jpg

Each folder name = person name.

---

## Pipeline

Camera → Face Detection → FaceNet Embedding → Cosine Similarity → Recognition
