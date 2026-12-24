# Video-Based Dynamic Human Authentication

A desktop app that recognizes people passing a gate from a live webcam feed and **logs who entered and when**. Unknown faces are saved for review.

**Try it live in your browser: https://iamsrkg.github.io/Video-Based-Dynamic-Human-Authentication-System/** (camera or photos; nothing leaves your device)

It began in 2020 as a Python desktop app with a Tkinter window. Later I added a browser version that runs the same pipeline with OpenCV.js in a Web Worker and a JavaScript port of the LBPH recognizer, with unit tests and automatic deployment to GitHub Pages.

## Features

- Enroll a person from the webcam: about 60 face crops saved under their ID and name
- Train an LBPH face recognizer on everyone enrolled, on an ordinary CPU
- Recognize faces in the live feed and log each known person's ID, name, date and time to a CSV file
- Save crops of unknown faces for later review
- The same flow in the browser, with adjustable thresholds and a downloadable visitor record, where no frame or face leaves the device

## How it works

```mermaid
flowchart LR
    subgraph Enroll
        C1[Camera or photos] --> D1[Haar cascade finds the face]
        D1 --> S1[Grayscale face crops saved under the person ID]
    end
    subgraph Train
        S1 --> T[LBPH model learns each person]
    end
    subgraph Recognize
        C2[Live camera frame] --> D2[Haar cascade finds each face]
        D2 --> P[LBPH predicts an ID and a distance]
        P -->|distance under 50| L[Known: ID, name, date and time go into the record]
        P -->|distance over 75| U[Unknown: face crop saved for review]
        L --> CSV[Session record written as CSV]
    end
    T --> P
```

1. **Enroll** (*Take Images*): enter a numeric ID and a name. The app captures about 60 face crops from the webcam using a **Haar cascade** detector (`haarcascade_frontalface_default.xml`) and saves them as grayscale images.
2. **Train** (*Train Images*): trains an **LBPH** (Local Binary Pattern Histograms) face recognizer (OpenCV `cv2.face`) on the enrolled faces and saves the model.
3. **Recognize** (*Track Images*): for each detected face in the live feed, the model predicts an ID and a confidence distance:
   - distance **< 50**: a known person. Their ID, name, date and time go into the session record.
   - distance **> 75**: the face crop is saved to `ImagesUnknown/` for review.
   - Pressing `q` ends the session and writes the record to `record/record_<date>_<time>.csv`.

**Why LBPH?** It's fast on a CPU, works with only a few dozen samples per person, and handles lighting changes better than Eigenfaces or Fisherfaces. That suits a low-cost gate camera.

## Run it

Needs Python 3.9+ and a webcam.

```bash
pip install -r requirements.txt
python train.py
```

The app creates its data folders on first run (`TrainingImage/`, `TrainingImageLabel/`, `visitor_detail/`, `ImagesUnknown/`, `record/`). They're git-ignored because they hold **biometric data** of real people.

### Tested
The enrollment, training and recognition pipeline is smoke-tested headlessly, with synthetic face images, against Python 3.12 and OpenCV 5.0 (contrib). The live capture and tracking loops need a physical webcam.

## Web version (`web/`)
The same take images, train and track flow, running entirely in the browser:
- **Detection:** OpenCV.js 4.12 with the same Haar cascade and the same `detectMultiScale` parameters as `train.py`. It runs in a **Web Worker**, so compiling the ~10 MB wasm never freezes the page. (OpenCV 5 moved `CascadeClassifier` out of the core build, which is why it's pinned to 4.12.)
- **Recognition:** `web/lbph.js`, a JavaScript port of OpenCV's LBPH: the extended LBP operator, an 8×8 grid of normalized histograms, and chi-square nearest neighbour. It's unit-tested in `web/lbph.test.mjs`.
- **Same decisions:** distance < 50 is logged once per person, and > 75 is saved as unknown. Both thresholds are adjustable, and the visitor record downloads as the same `record_<date>_<time>.csv`.
- **Privacy:** frames, faces and the model stay in the tab, and a reload wipes them.

```bash
node --test web/lbph.test.mjs          # tests
# serve web/ plus the cascade file with any static server, e.g.
cp haarcascade_frontalface_default.xml web/ && npx serve web
```
GitHub Actions runs the tests and deploys to GitHub Pages on every push.

## Stack
- **Desktop app:** Python · OpenCV with contrib (Haar cascade + LBPH) · NumPy · pandas · Pillow · Tkinter
- **Web version:** JavaScript · OpenCV.js 4.12 in a Web Worker · a JavaScript LBPH port · Node test runner · GitHub Pages

`setup.py` packages the app as a Windows executable with cx_Freeze (`python setup.py build`).

## Project structure

```
train.py                              the desktop app: Tkinter window, enroll, train, track
haarcascade_frontalface_default.xml   OpenCV's frontal face detector
requirements.txt                      Python dependencies
setup.py                              cx_Freeze build of a Windows executable
web/
  index.html, style.css, app.js       the browser app: camera or photos, enroll, train, track, CSV download
  cv-worker.js                        OpenCV.js face detection in a Web Worker
  lbph.js, lbph.test.mjs              the LBPH recognizer port and its unit tests
.github/workflows/pages.yml           runs the tests and deploys web/ to GitHub Pages
```

## Author

Sudheer Kumar Gupta · [GitHub](https://github.com/iamsrkg) · [Portfolio](https://iamsrkg.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/iamsrkg)
