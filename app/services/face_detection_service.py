import cv2
import numpy as np
from fastapi import HTTPException, status

from app.core.config import (
    DEFAULT_FACE_MIN_NEIGHBORS,
    DEFAULT_FACE_MIN_RELATIVE_SIZE,
    DEFAULT_FACE_MIN_SIZE,
    DEFAULT_FACE_SCALE_FACTOR,
)
from app.schemas.face import FaceBox


class FaceDetectionService:
    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        alt_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.alt_face_cascade = cv2.CascadeClassifier(alt_cascade_path)

        if self.face_cascade.empty():
            raise RuntimeError("Could not load OpenCV Haar Cascade model.")

    def detect_faces(
        self,
        image: np.ndarray,
        scale_factor: float = DEFAULT_FACE_SCALE_FACTOR,
        min_neighbors: int = DEFAULT_FACE_MIN_NEIGHBORS,
        min_size: int = DEFAULT_FACE_MIN_SIZE,
    ) -> list[FaceBox]:
        try:
            grayscale_image = self.prepare_grayscale_image(image)
            effective_min_size = self.calculate_effective_min_size(
                grayscale_image,
                min_size,
            )
            detected_faces = self.detect_with_cascades(
                grayscale_image=grayscale_image,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=(effective_min_size, effective_min_size),
            )
        except cv2.error as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not process image for face detection.",
            ) from exc

        return [
            FaceBox(x=int(x), y=int(y), width=int(width), height=int(height))
            for x, y, width, height in detected_faces
        ]

    @staticmethod
    def calculate_effective_min_size(
        grayscale_image: np.ndarray,
        min_size: int,
    ) -> int:
        image_height, image_width = grayscale_image.shape[:2]
        relative_min_size = int(
            min(image_height, image_width) * DEFAULT_FACE_MIN_RELATIVE_SIZE
        )
        return max(min_size, relative_min_size)

    def detect_with_cascades(
        self,
        grayscale_image: np.ndarray,
        scaleFactor: float,
        minNeighbors: int,
        minSize: tuple[int, int],
    ) -> list[tuple[int, int, int, int]]:
        detections: list[tuple[int, int, int, int]] = []
        enhanced_images = [
            grayscale_image,
            self.enhance_contrast(grayscale_image),
        ]

        cascades = [
            self.face_cascade,
            self.alt_face_cascade,
        ]

        for cascade in cascades:
            if cascade.empty():
                continue

            for candidate_image in enhanced_images:
                detections.extend(
                    self.run_cascade(
                        cascade,
                        candidate_image,
                        scaleFactor,
                        minNeighbors,
                        minSize,
                    )
                )

        return self.merge_overlapping_faces(detections)

    @staticmethod
    def prepare_grayscale_image(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def enhance_contrast(grayscale_image: np.ndarray) -> np.ndarray:
        return cv2.equalizeHist(grayscale_image)

    @staticmethod
    def run_cascade(
        cascade: cv2.CascadeClassifier,
        grayscale_image: np.ndarray,
        scaleFactor: float,
        minNeighbors: int,
        minSize: tuple[int, int],
    ) -> list[tuple[int, int, int, int]]:
        faces = cascade.detectMultiScale(
            grayscale_image,
            scaleFactor=scaleFactor,
            minNeighbors=minNeighbors,
            minSize=minSize,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(map(int, face)) for face in faces]

    @classmethod
    def merge_overlapping_faces(
        cls,
        faces: list[tuple[int, int, int, int]],
        iou_threshold: float = 0.35,
    ) -> list[tuple[int, int, int, int]]:
        sorted_faces = sorted(faces, key=lambda face: face[2] * face[3], reverse=True)
        merged_faces: list[tuple[int, int, int, int]] = []

        for face in sorted_faces:
            if all(cls.calculate_iou(face, existing) < iou_threshold for existing in merged_faces):
                merged_faces.append(face)

        return sorted(merged_faces, key=lambda face: (face[1], face[0]))

    @staticmethod
    def calculate_iou(
        first_face: tuple[int, int, int, int],
        second_face: tuple[int, int, int, int],
    ) -> float:
        x1, y1, width1, height1 = first_face
        x2, y2, width2, height2 = second_face

        first_right = x1 + width1
        first_bottom = y1 + height1
        second_right = x2 + width2
        second_bottom = y2 + height2

        intersection_left = max(x1, x2)
        intersection_top = max(y1, y2)
        intersection_right = min(first_right, second_right)
        intersection_bottom = min(first_bottom, second_bottom)

        intersection_width = max(0, intersection_right - intersection_left)
        intersection_height = max(0, intersection_bottom - intersection_top)
        intersection_area = intersection_width * intersection_height
        union_area = (width1 * height1) + (width2 * height2) - intersection_area

        if union_area == 0:
            return 0.0

        return intersection_area / union_area

    def detect_faces_with_annotations(
        self,
        image: np.ndarray,
        scale_factor: float = DEFAULT_FACE_SCALE_FACTOR,
        min_neighbors: int = DEFAULT_FACE_MIN_NEIGHBORS,
        min_size: int = DEFAULT_FACE_MIN_SIZE,
    ) -> tuple[list[FaceBox], np.ndarray]:
        faces = self.detect_faces(
            image,
            scale_factor=scale_factor,
            min_neighbors=min_neighbors,
            min_size=min_size,
        )
        annotated_image = image.copy()

        for face in faces:
            self.draw_face_box(annotated_image, face)

        return faces, annotated_image

    @staticmethod
    def draw_face_box(image: np.ndarray, face: FaceBox) -> None:
        cv2.rectangle(
            image,
            (face.x, face.y),
            (face.x + face.width, face.y + face.height),
            color=(255, 0, 0),
            thickness=2,
        )
        cv2.putText(
            image,
            "face",
            (face.x, max(20, face.y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )


face_detection_service = FaceDetectionService()
