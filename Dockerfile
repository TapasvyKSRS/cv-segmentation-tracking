# The tracker without ROS and without the learned detector.
#
#   docker build -t person-tracker .
#   docker run --rm person-tracker

# 1. Start from a small Linux that already has Python.
FROM python:3.12-slim

# 2. Everything below happens in this folder inside the image.
WORKDIR /app

# 3. Install the packages first. Docker remembers this step, so it only runs
#    again when requirements.txt changes, not after every change of the code.
#    The headless OpenCV needs no display.
COPY requirements.txt .
RUN sed -i 's/^opencv-python/opencv-python-headless/' requirements.txt \
    && pip install --no-cache-dir -r requirements.txt

# 4. Copy the code. .dockerignore lists what stays out.
COPY . .

# 5. What runs when the container starts. It can be replaced in "docker run".
CMD ["python", "main.py", "--demo", "crowd"]
