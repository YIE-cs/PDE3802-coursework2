FROM ros:jazzy-ros-base
 
# ROS packages: demos (Week 9) + TF tools and RViz (Week 11)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-demo-nodes-cpp ros-jazzy-demo-nodes-py ros-jazzy-turtlesim \
    ros-jazzy-tf2-ros ros-jazzy-tf2-tools ros-jazzy-rviz2 \
    python3-pip v4l-utils nano less iputils-ping \
    && rm -rf /var/lib/apt/lists/*
 
# Vision stack. ROS Jazzy is built against NumPy 1.x, so keep NumPy below 2.
RUN pip3 install --no-cache-dir --break-system-packages "numpy<2"
# CPU-only PyTorch (the default PyPI wheel for arm64 pulls in large CUDA libraries)
RUN pip3 install --no-cache-dir --break-system-packages \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip3 install --no-cache-dir --break-system-packages \
    "numpy<2" "opencv-python==4.11.0.86" ultralytics ncnn
 
# Source ROS (and our workspace, once built) in every shell
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc \
 && echo "[ -f /root/ros2_ws/install/setup.bash ] && source /root/ros2_ws/install/setup.bash" >> /root/.bashrc
WORKDIR /root/ros2_ws
CMD ["bash"]
