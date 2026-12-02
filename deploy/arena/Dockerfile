# RL-D2 walking controller for HIM Arena's Unitree G1 runner.
#
# Same base image and message build as the builder kit's template/Dockerfile; the
# kit's template/policy.py is replaced by deploy/arena/controller and the trained
# policy bundle. Everything is installed at build time; nothing is fetched at start.
#
# Build from deploy/arena with the unpacked kit as a named context (see build.sh):
#   docker buildx build --platform linux/arm64 --load \
#     --build-context kit=.kit/g1-builder-kit -f Dockerfile -t rld2-g1:hw-01 .
FROM ros:foxy-ros-base
SHELL ["/bin/bash", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake python3-colcon-common-extensions \
    ros-foxy-rosidl-default-generators ros-foxy-rmw-fastrtps-cpp ros-foxy-std-srvs \
    python3-numpy \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /submission
COPY --from=kit ros2/him_safety_interfaces /submission/interfaces
RUN source /opt/ros/foxy/setup.bash \
    && colcon build --base-paths interfaces --packages-select him_safety_interfaces
COPY controller /submission/controller
COPY bundle /submission/bundle
COPY entrypoint.sh selftest.py /submission/
# Fail the build, not the robot run, if the policy, the messages or the controller are broken.
RUN source /opt/ros/foxy/setup.bash && source /submission/install/setup.bash \
    && cd /submission && python3 selftest.py --build
ARG RLD2_COMMIT=unknown
LABEL org.opencontainers.image.title="rld2-g1-walk" \
      org.opencontainers.image.source="https://github.com/arhaamatiq/rl-d2" \
      org.opencontainers.image.revision="${RLD2_COMMIT}" \
      org.opencontainers.image.description="RL-D2 PPO walking policy for a 29-DoF Unitree G1 behind the HIM Arena safety interface. Joints and IMU only."
ENV RLD2_COMMIT=${RLD2_COMMIT} PYTHONUNBUFFERED=1
ENTRYPOINT ["/bin/bash", "/submission/entrypoint.sh"]
