# Service-Robot-with-Fire-and-Smoke-detection
This project integrates a service robot with a fire and smoke detection system. 
It is designed to patrol indoor environments, detect fire or smoke, and alert users in real-time. 
The system aims to enhance safety in homes, offices, and public spaces.

## Features
- Real-time fire and smoke detection using a custom-trained model.
- Human detection using a pre-trained model to avoid false alarms.
- Trajectory analysis of light sources to distinguish between fire and other light sources (e.g., flashlights, flickering wires).
- Automated alert system (notifications or alarms) when fire or smoke is detected.
- Integration with service robot for autonomous patrolling.

## System Architecture
1. **Robot Navigation**: The service robot patrols the assigned area using ROS2 navigation stack.
2. **Fire & Smoke Detection**: Video feed is processed by a custom detection model.
3. **Light Source Tracking**: Center-of-Bounding-Box and line trajectory analysis reduce false positives from non-fire light sources.
4. **Alert System**: When fire or smoke is detected, an alert is triggered via notifications or sounds.
