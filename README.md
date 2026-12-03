# NE111 Plot Digitizer

A single-page Streamlit application for extracting x-y coordinates from graph images.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy

Push `app.py` and `requirements.txt` to a GitHub repository, then create a Streamlit Community Cloud app using that repository and `app.py` as the entry point.

## Notes

- Supports PNG, JPG/JPEG, GIF (first frame), TIFF, colour, and greyscale uploads.
- Uses three image clicks (origin, x reference, y reference) to calibrate the graph.
- The two reference vectors allow calibration when the scanned graph axes are rotated or skewed.
- Each axis can be set independently to linear or logarithmic.
- CSV output uses two header rows followed by coordinate pairs for each dataset.
- This is a starting implementation and should be tested with representative course graphs before submission.
