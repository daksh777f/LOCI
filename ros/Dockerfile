# ROS 2 Jazzy with Vestige. Build it from the root of the repository:
#   docker build -f ros/Dockerfile -t vestige-ros .
#   docker run --rm --net host vestige-ros
FROM ros:jazzy-ros-core
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-pip python3-numpy ros-jazzy-vision-msgs ros-jazzy-tf2-ros-py \
      ros-jazzy-message-filters && rm -rf /var/lib/apt/lists/*
WORKDIR /vestige
COPY pyproject.toml README.md LICENSE ./
COPY vestige vestige
COPY ros ros
# NumPy 1 of Ubuntu stays, because the ROS packages are built against it.
RUN pip install --break-system-packages --no-cache-dir "numpy<2" .
CMD ["python3", "-m", "vestige.ros.node"]
