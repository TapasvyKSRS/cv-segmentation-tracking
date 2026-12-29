# The tracker as a ROS 2 node. Build it from the project folder:
#
#   docker build -t person-tracker-ros -f ros2/Dockerfile .
#
# With PyTorch, for the learned detector (much larger, runs on the CPU):
#
#   docker build -t person-tracker-ros --build-arg TORCH=yes -f ros2/Dockerfile .

FROM ros:jazzy-ros-base

ARG TORCH=no

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3-numpy python3-opencv python3-pip python3-scipy \
        ros-jazzy-vision-msgs \
    && rm -rf /var/lib/apt/lists/*

RUN if [ "$TORCH" = "yes" ]; then \
        pip3 install --no-cache-dir --break-system-packages torch torchvision \
            --index-url https://download.pytorch.org/whl/cpu; \
    fi

WORKDIR /app
COPY . .

# The start script of the base image loads ROS 2 before it runs this.
CMD ["ros2", "launch", "ros2/demo.launch.py"]
