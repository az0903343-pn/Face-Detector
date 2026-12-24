# AI Face, Age & Gender Detector

Streamlit app that detects faces and estimates age and gender.

## Features
- Photo upload (multiple faces)
- Live camera detection (WebRTC)
- Camera snapshot
- Result download

## Models
| Task | Model | Source |
|---|---|---|
| Face detection | YuNet | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) |
| Age and gender | genderage (buffalo_s) | [InsightFace](https://github.com/deepinsight/insightface) |

These are pre-trained models. InsightFace's pre-trained models are for
**non-commercial research use only**.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
Age and gender are estimates. Lighting, pose, image quality and dataset bias
affect the results. Do not use this for decisions about people.
