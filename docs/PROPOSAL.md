Fog and Edge Computing
Smartphone Motion-Controlled
Racing Game Using Multimodal
Edge AI
Project Proposal and Technical Handover
Smartphone Sensors
Camera Phone
Edge AI Node
Racing Game
Academic Project Draft
December 2026

Contents
1

List of Figures
2

List of Tables
3

Chapter 1
Project Overview
1.1
Introduction
This project proposes the development of a smartphone-based motion controller for a PC
racing game using a distributed Fog and Edge Computing architecture.
The system transforms two smartphones into complementary input devices:
-
The first smartphone acts as a motion controller, acquiring gyroscope and accelerom-
eter measurements.
-
The second smartphone acts as a camera device, observing the player and recogniz-
ing predefined visual gestures.
A dedicated edge node receives the information from both smartphones, processes the
sensor data, performs machine learning inference, and combines the resulting predictions
to determine the appropriate game controls.
A destination device receives the final control commands and translates them into inputs
for a PC racing game.
The selected game is Asphalt 9: Legends, currently listed on PC as Asphalt Legends.
1.2
Main Objective
The main objective is to design and implement a real-time, multimodal edge-computing
system capable of controlling a racing game through physical smartphone movements and
camera-recognized gestures.
The project aims to demonstrate:
-
IoT sensor acquisition using smartphone hardware.
-
Distributed communication between multiple devices.
-
Real-time data preprocessing.
4

Smartphone-Controlled Racing System Edge AI Project
-
Machine learning inference at the edge.
-
Computer vision and gesture recognition.
-
Multimodal sensor fusion.
-
Model optimization and quantization.
-
Low-latency interaction with an external application.
-
Performance evaluation of an edge-based architecture.
1.3
Project Concept
The player holds the first smartphone horizontally with both hands, similar to holding a
traditional mobile racing game controller.
The phone's movements are interpreted as driving commands.
The second smartphone is positioned in front of the player and uses its camera to recognize
visual gestures.
The camera has two primary responsibilities:
1.
Activating and deactivating the controller.
2.
Recognizing additional gestures for special in-game actions.
The two sources of information are processed at the edge, where their outputs are com-
bined into a unified control state.
5

Chapter 2
System Architecture
2.1
Architectural Overview
The proposed system contains three logical device roles:
1.
Smartphone 1: Motion Sensor / IoT Device.
2.
Smartphone 2: Camera / Vision Device.
3.
Laptop A: Edge Processing Node.
4.
Laptop B: Destination / Game Host.
Although the architecture contains four physical-device roles when both smartphones
and both laptops are counted, the two laptops may be physically represented by a single
computer.
The logical separation between the edge node and destination must nevertheless be pre-
served.
2.2
Architecture Diagram
Smartphone 1
Gyroscope + Accelerometer
Smartphone 2
Camera / Visual Gestures
Laptop A: Edge Node
Preprocessing + AI Inference
Multimodal Fusion
Laptop B: Destination
Game Input Controller
Asphalt Legends
PC Racing Game
Figure 2.1: Logical architecture of the proposed system
6

Smartphone-Controlled Racing System Edge AI Project
2.3
Device 1: Motion Controller
The first smartphone represents the IoT sensor device.
It is held horizontally using both hands.
Its responsibilities include:
-
Acquiring gyroscope measurements.
-
Acquiring accelerometer measurements.
-
Attaching timestamps to sensor readings.
-
Transmitting measurements to the edge node.
2.3.1
Gyroscope
The gyroscope measures angular velocity around three axes:
G
= (
G
x
; G
y
; G
z
)
It is useful for detecting rotational movements, including left and right steering motions.
However, a gyroscope measures angular velocity rather than absolute orientation. Orien-
tation estimation may therefore require sensor fusion or integration.
2.3.2
Accelerometer
The accelerometer measures acceleration along three axes:
A
= (
A
x
; A
y
; A
z
)
Its measurements include the effect of gravity when the device is relatively stationary.
It can contribute to estimating the phone's orientation and detecting forward/backward
tilting movements.
2.3.3
Sensor Fusion
Combining gyroscope and accelerometer measurements can provide a more stable repre-
sentation of phone movement and orientation.
A calibration procedure will be required to determine the user's natural neutral holding
position.
7

Smartphone-Controlled Racing System Edge AI Project
2.4
Device 2: Camera Smartphone
The second smartphone represents the visual sensing component of the system.
It uses its camera to observe the player and recognize predefined hand gestures.
Its main responsibilities are:
-
Capturing camera frames.
-
Providing visual information to the edge node.
-
Supporting controller activation and deactivation.
-
Recognizing additional gameplay gestures.
-
Potentially detecting whether the player remains in the camera's field of view.
2.4.1
Controller Activation
The camera can recognize a predefined gesture to activate the controller.
For example:
-
Open palm: activate the controller.
-
Closed fist: deactivate the controller.
These gestures are initial proposals and must be tested for reliability.
The camera does not directly control the game.
Instead, it sends a recognized event to the edge node, which manages the controller's
operational state.
2.4.2
Special Gameplay Gestures
The camera may also recognize additional gestures during gameplay.
Potential examples include:
-
Thumbs up: activate Nitro.
-
A predefined hand pose: initiate Drift.
-
Other distinguishable hand gestures for additional commands.
The final gesture vocabulary will be selected after testing recognition accuracy and com-
fort.
8

Smartphone-Controlled Racing System Edge AI Project
2.4.3
User-Presence Detection
An optional feature is detecting whether the player remains in front of the camera.
If the player leaves the camera's field of view, the system may temporarily deactivate the
controller.
This can prevent unexpected control inputs.
9

Chapter 3
Edge Processing and Multimodal AI
3.1
Edge Node Responsibilities
Laptop A is the central processing component.
It receives data from both smartphones and performs the main processing operations.
Its responsibilities include:
1.
Receiving motion-sensor data.
2.
Receiving camera data or visual features.
3.
Validating incoming messages.
4.
Preprocessing sensor measurements.
5.
Processing camera information.
6.
Running the relevant machine learning inference.
7.
Combining the results of both modalities.
8.
Managing controller states.
9.
Sending final control commands to the destination.
3.2
Multimodal Sensor Fusion
The system combines two different modalities.
Table 3.1: Input modalities
Modality Input Purpose
Motion Gyroscope and accelerometer Continuous driving controls
Vision Camera frames Activation, deactivation and special
gestures
10

Smartphone-Controlled Racing System Edge AI Project
The modalities do not necessarily need to recognize the same actions.
Instead, each modality handles the tasks for which it is most appropriate.
The edge node combines their outputs into a single control state.
3.2.1
Possible Processing Strategy
A possible strategy is to process each modality independently:
1.
Motion preprocessing and inference.
2.
Visual preprocessing and gesture recognition.
3.
Combination of predictions.
4.
Controller-state validation.
5.
Generation of the final game-control message.
The final implementation may use separate models for the two modalities, or a more
integrated approach.
This decision will depend on the computational requirements and the chosen vision model.
3.3
Controller State Management
A dedicated controller state manager will maintain the operational state of the system.
Two primary states are proposed:
Table 3.2: Controller states
State Behavior
Inactive Motion predictions cannot control the game. The system waits for an acti-
vation gesture.
Active Motion and recognized visual gestures can generate game commands.
When the controller becomes inactive, the edge node must send a neutral control state to
the destination.
The destination must release all currently held game keys.
This prevents the vehicle from continuing to accelerate or steer after deactivation.
11

Chapter 4
Game Control Design
4.1
Selected Game
The selected target is Asphalt 9: Legends, currently known on PC as Asphalt Legends.
Official Steam page:
https://store.steampowered.com/app/1815780/Asphalt_Legends/
The game was selected because the project aims to provide a visually appealing arcade
racing experience with supercars and modern racing mechanics.
Manual controls will be preferred over TouchDrive, provided that the installed PC version
supports the required control configuration.
4.2
Required Game Actions
The system aims to support the following actions:
Table 4.1: Target game actions
Action Purpose Candidate Input
Steer Left Turn left Motion
Steer Right Turn right Motion
Accelerate Increase speed Motion
Brake Reduce speed Motion
Nitro Activate speed boost Camera gesture
Drift Initiate drifting Camera gesture
The actual PC keyboard bindings must be inspected and tested in the installed game.
They must not be assumed or hardcoded before verification.
12

Smartphone-Controlled Racing System Edge AI Project
4.3
Continuous and Momentary Controls
The game actions have different behavioral requirements.
4.3.1
Continuous Controls
These actions remain active while the corresponding movement is detected:
-
Steering left.
-
Steering right.
-
Acceleration.
-
Braking.
The system must manage key-down and key-up states.
4.3.2
Momentary Controls
These actions are triggered by a recognized gesture:
-
Nitro.
-
Drift, depending on the game's actual input behavior.
The system must prevent a sustained gesture from accidentally triggering repeated com-
mands.
4.4
Destination Device
Laptop B acts as the destination and game host.
Its responsibilities are:
-
Receiving control-state messages.
-
Mapping abstract actions to verified game keys.
-
Managing active and released keys.
-
Sending the required inputs to the game.
-
Releasing all keys when communication becomes stale.
The game-control implementation must be tested against the actual input method sup-
ported by the game.
13

Chapter 5
Machine Learning Approach
5.1
Dataset Generation
The initial plan is to generate a synthetic dataset using Python.
The generated data must represent plausible smartphone movements rather than arbitrary
random values.
The dataset should include:
-
Neutral holding positions.
-
Left and right rotations.
-
Forward and backward tilting.
-
Different movement intensities.
-
Different movement durations.
-
Transitions between actions.
-
Sensor noise and small hand movements.
-
Baseline offsets and drift.
-
Simultaneous movements, such as steering while accelerating.
Real smartphone readings should be collected to calibrate and validate the synthetic data.
Synthetic-only training may not generalize well to real sensor behavior.
5.2
Candidate Motion Model
A compact one-dimensional Convolutional Neural Network (1D CNN) is the proposed
candidate for motion time-series classification.
The model may receive windows containing six sensor channels:
14



Smartphone-Controlled Racing System Edge AI Project
X
= [
G
x
; G
y
; G
z
; A
x
; A
y
; A
z
]
An illustrative input window could contain 100 samples and six channels:
X
2
R
100
x
6
The final sampling frequency and window size must be determined experimentally.
5.3
Model Output Design
A conventional single-label classifier would be insufficient if the user can steer and accel-
erate simultaneously.
The model should therefore support multiple independent control outputs.
Possible formulations include:
-
Multi-label classification.
-
Multiple output heads.
-
Regression for continuous control values.
-
A hybrid approach combining continuous outputs and discrete action recognition.
The final formulation is not yet decided.
It must preserve the ability to perform simultaneous actions.
5.4
Computer Vision Model
The camera component will require a suitable hand-gesture recognition approach.
Potential approaches include:
-
Hand landmark detection.
-
Hand-pose classification.
-
Lightweight image classification.
-
A pretrained hand-tracking model with a custom gesture classifier.
The goal is to keep visual processing efficient enough for real-time operation on the avail-
able edge hardware.
15

Smartphone-Controlled Racing System Edge AI Project
5.5
Optimization and Quantization
The motion model and potentially the vision model will be optimized for edge deployment.
Possible techniques include:
-
Model-size reduction.
-
Quantization.
-
Efficient inference runtimes.
-
Input preprocessing optimization.
Integer quantization may be considered if it is supported by the selected model architec-
ture and runtime.
The project should compare model performance before and after optimization.
16

Chapter 6
Additional Features
The following features are proposed to improve the usability, reliability, and academic
value of the system.
6.1
Controller Calibration
Before gameplay, the user performs a calibration procedure.
Possible steps:
1.
Hold the phone in the intended landscape position.
2.
Keep it still for a short period.
3.
Record the neutral sensor baseline.
4.
Perform left and right steering movements.
5.
Perform forward and backward tilts.
6.
Determine appropriate sensitivity thresholds.
Calibration is important because different users may hold the phone at different natural
angles.
6.2
Real-Time Monitoring Dashboard
A monitoring interface is proposed to display the system's operational information.
Possible dashboard elements include:
-
Controller active/inactive status.
-
Current recognized hand gesture.
17

Smartphone-Controlled Racing System Edge AI Project
-
Gyroscope values.
-
Accelerometer values.
-
Steering direction.
-
Acceleration and braking state.
-
Model confidence.
-
Edge inference latency.
-
End-to-end communication latency.
-
CPU and memory consumption.
The dashboard will be useful for debugging, demonstration, and experimental evaluation.
6.3
Emergency Neutral State
The system should implement a safe fallback mechanism.
If the phone disconnects, data becomes stale, or the controller is deactivated:
1.
The edge node detects the condition.
2.
A neutral control message is generated.
3.
The destination releases all active keys.
4.
The system waits for valid input before resuming control.
6.4
User-Presence Detection
The camera may detect whether the player remains in the expected field of view.
If the player disappears, the controller may temporarily deactivate.
This feature is optional and should not replace the explicit deactivation mechanism.
6.5
Edge Versus Cloud Comparison
An additional experiment may compare local edge inference against remote inference.
The comparison could measure:
-
Inference latency.
-
Network transmission overhead.
18

Smartphone-Controlled Racing System Edge AI Project
-
End-to-end response time.
-
Reliability under network variation.
-
Resource consumption.
This experiment would help demonstrate the advantages and limitations of edge process-
ing.
19

Chapter 7
Software Architecture
7.1
Proposed Repository Structure
The following structure is a starting proposal. The exact implementation should remain
modular without introducing unnecessary components.
smartphone-racing-edge-ai/
|
|-- iot-device/
| |-- sensor_client/
| | |-- acquisition.py
| | |-- sensor_config.py
| | `-- sender.py
| `-- README.md
|
|-- camera-device/
| |-- camera_client/
| | |-- acquisition.py
| | |-- camera_config.py
| | `-- sender.py
| `-- README.md
|
|-- edge-node/
| |-- receiver/
| |-- preprocessing/
| |-- motion_inference/
| |-- vision_inference/
| |-- fusion/
| |-- control_state/
| `-- main.py
|
|-- destination/
| |-- receiver/
| |-- game_controller/
| `-- main.py
|
|-- ml/
20

Smartphone-Controlled Racing System Edge AI Project
| |-- data_generation/
| |-- preprocessing/
| |-- training/
| |-- evaluation/
| |-- optimization/
| `-- models/
|
|-- shared/
| |-- messages.py
| |-- config.py
| `-- protocol.md
|
|-- tests/
|
|-- docs/
|
|-- requirements/
|
|-- README.md
`-- .gitignore
7.2
Module Responsibilities
Table 7.1: Main software modules
Module Responsibility
iot-device Phone sensor acquisition and transmission
camera-device Camera acquisition and transmission
edge-node Receiving, preprocessing, inference and fusion
destination Game-control message reception and input mapping
ml Dataset generation, training and optimization
shared Message formats and shared configuration
tests Component and integration testing
docs Architecture, experiments and decisions
7.3
Communication
A lightweight communication protocol is sufficient for the current project.
WebSockets are a candidate for continuous data transmission.
TCP or UDP may also be evaluated if a different trade-off between reliability and latency
is required.
Heavyweight infrastructure such as Kafka or Airflow is not currently necessary.
21



Smartphone-Controlled Racing System Edge AI Project
7.3.1
Motion Message Example
{
"device_id": "motion-phone",
"sequence": 1042,
"timestamp": 1790000000.125,
"gyro": {
"x": 0.01,
"y": -0.04,
"z": 0.18
},
"accel": {
"x": 0.12,
"y": 0.03,
"z": 9.72
}
}
The values are illustrative only.
7.3.2
Vision Message Example
A vision message may initially contain camera frames or encoded image data.
An alternative is to transmit extracted hand landmarks and gesture predictions.
The choice between raw frames and extracted features is an important architectural de-
cision.
7.3.3
Control Message Example
{
"sequence": 1042,
"controller_active": true,
"controls": {
"steer_left": false,
"steer_right": true,
"accelerate": true,
"brake": false,
"nitro": false,
"drift": false
}
}
This example illustrates a possible control-state message. The final protocol must distin-
guish persistent control states from one-time events.
22

Chapter 8
Hardware and Technical Constraints
8.1
Available Laptop
The available laptop is a Dell Vostro 14 5410.
Table 8.1: Available hardware
Component Specification
Processor Intel Core i5-11320H
Memory 16 GB RAM
Graphics Integrated Intel Iris Xe
Storage 512 GB SSD
8.2
Design Implications
The system must account for limited gaming and computational resources.
Important considerations:
-
Asphalt Legends must be tested on the actual laptop.
-
Graphics settings may need to be reduced.
-
Motion inference should use a lightweight model.
-
Camera processing should avoid unnecessary high-resolution or high-frame-rate work-
loads.
-
Edge inference and the game may compete for CPU and memory.
-
Model optimization and quantization should be evaluated experimentally.
The system should prioritize responsiveness and reliability over unnecessarily complex
models.
23

Chapter 9
Development Roadmap
The project should be developed incrementally. Each phase should be validated before
moving to the next.
9.1
Phase 1: Game Validation
-
Install Asphalt Legends.
-
Test performance on the available laptop.
-
Enable manual controls.
-
Inspect actual keyboard bindings.
-
Test each required game action.
-
Verify the selected input automation method.
Expected result:
A working target game and verified input controls.
9.2
Phase 2: Sensor Validation
-
Configure the first smartphone in landscape.
-
Inspect gyroscope and accelerometer axes.
-
Record neutral holding position.
-
Record steering and tilting movements.
-
Test candidate gesture repeatability.
-
Determine a practical sampling rate.
Expected result:
A validated motion-control input specification.
24

Smartphone-Controlled Racing System Edge AI Project
9.3
Phase 3: Camera Validation
-
Position the second smartphone.
-
Test camera acquisition.
-
Select activation and deactivation gestures.
-
Test special-action gestures.
-
Evaluate detection reliability.
-
Determine whether raw frames or landmarks should be transmitted.
Expected result:
A validated visual-control input specification.
9.4
Phase 4: Communication
-
Implement motion data transmission.
-
Implement camera data transmission.
-
Implement edge reception.
-
Implement edge-to-destination communication.
-
Test message validation and timeouts.
Expected result:
Reliable communication between all logical components.
9.5
Phase 5: Rule-Based Control Prototype
Before integrating machine learning, use simple thresholds and rules to validate the control
pipeline.
-
Implement steering.
-
Implement acceleration and braking.
-
Implement controller activation.
-
Implement key-down and key-up management.
-
Test neutral-state handling.
Expected result:
Basic phone-controlled gameplay without ML inference.
25

Smartphone-Controlled Racing System Edge AI Project
9.6
Phase 6: Dataset and Model Development
-
Collect representative sensor readings.
-
Generate realistic synthetic examples.
-
Label and segment the data.
-
Train the selected motion model.
-
Develop the visual gesture recognizer.
-
Evaluate the models independently.
Expected result:
Models capable of recognizing the validated input patterns.
9.7
Phase 7: Optimization and Deployment
-
Optimize the models.
-
Apply quantization where appropriate.
-
Compare model size and accuracy.
-
Measure inference latency.
-
Deploy inference to the edge node.
Expected result:
An optimized edge inference pipeline.
9.8
Phase 8: Multimodal Integration
-
Combine motion and vision predictions.
-
Implement controller-state management.
-
Implement special-action recognition.
-
Integrate the destination controller.
-
Test simultaneous driving actions.
Expected result:
A complete multimodal smartphone-controlled racing system.
26

Smartphone-Controlled Racing System Edge AI Project
9.9
Phase 9: Evaluation
-
Measure end-to-end latency.
-
Measure inference latency.
-
Measure CPU and memory usage.
-
Evaluate gesture recognition.
-
Evaluate network reliability.
-
Compare edge and remote inference if feasible.
-
Document limitations and experimental results.
Expected result:
An evaluated and documented edge-computing solution.
27

Chapter 10
Evaluation Strategy
10.1
Machine Learning Evaluation
For classification tasks, possible metrics include:
-
Accuracy.
-
Precision.
-
Recall.
-
F1-score.
-
Confusion matrix.
-
False activation rate for special gestures.
If continuous control values are predicted, appropriate regression metrics such as MAE or
RMSE may be used.
10.2
System Evaluation
The system should be evaluated using:
-
Sensor-to-edge transmission delay.
-
Edge inference latency.
-
Edge-to-destination delay.
-
End-to-end control latency.
-
Dropped or stale messages.
-
CPU and memory consumption.
-
Game responsiveness and frame rate.
-
Behavior during disconnection.
28

Smartphone-Controlled Racing System Edge AI Project
10.3
Edge Computing Evaluation
The project should investigate whether local processing provides a practical advantage
over remote inference.
This can be evaluated by comparing response times, network overhead, and reliability.
29

Chapter 11
Current Decisions and Open
Questions
11.1
Established Decisions
Topic Decision
Project concept Smartphone motion-controlled PC racing game using
multimodal Edge AI.
Target game Asphalt 9: Legends / Asphalt Legends.
Motion device First smartphone using gyroscope and accelerometer.
Camera device Second smartphone using its camera.
Phone orientation Landscape, held with both hands.
Edge node Laptop A receives and processes the data.
Destination Laptop B receives predictions and controls the game.
Logical architecture Separate device and service responsibilities.
Physical deployment Edge and destination may share one physical laptop.
Motion data Gyroscope and accelerometer measurements.
Vision tasks Controller activation/deactivation and special ges-
tures.
Dataset Synthetic motion data, calibrated and validated with
real phone measurements.
Motion model One compact 1D CNN is the current candidate.
Deployment Optimized and quantized edge inference.
Communication Lightweight network communication.
Development Incremental implementation and validation.
11.2
Open Technical Questions
The following points must be investigated before final implementation decisions are made.
1.
Does the instructor require an actual AR/VR component, or is the edge-controlled
racing game sufficient for the assignment?
30

Smartphone-Controlled Racing System Edge AI Project
2.
Does Asphalt Legends run acceptably on the available Intel Iris Xe laptop?
3.
What are the actual PC keyboard bindings?
4.
Which phone API or application will provide continuous sensor readings?
5.
Which phone axes correspond to steering and forward/backward tilting?
6.
Which visual gestures can be detected reliably?
7.
Should the camera transmit raw frames, processed images, hand landmarks, or
gesture labels?
8.
Should vision inference run entirely on Laptop A, or should Phone 2 perform pre-
liminary processing?
9.
Should motion inference use multi-label classification, multiple output heads, re-
gression, or a hybrid formulation?
10.
What sampling frequency and window size provide the best balance between latency
and accuracy?
11.
Should communication use WebSockets, TCP, or UDP?
12.
Which input automation method is compatible with the installed game?
13.
Will the edge and destination services run on separate laptops or on one laptop as
separate processes?
31

Chapter 12
Final Project Vision
The final system is intended to demonstrate how multiple low-cost devices can cooperate
to provide an intelligent real-time interaction experience.
The first smartphone provides motion information for driving.
The second smartphone provides visual information for controller activation and addi-
tional gameplay gestures.
The edge node processes both modalities, performs machine learning inference, and com-
bines the predictions into a unified control state.
The destination device translates these decisions into game inputs.
Beyond the gameplay experience, the project demonstrates several important concepts:
-
IoT sensing.
-
Distributed systems.
-
Edge computing.
-
Computer vision.
-
Time-series machine learning.
-
Multimodal sensor fusion.
-
Model optimization and quantization.
-
Real-time communication.
-
Performance evaluation.
The goal is not simply to create a smartphone controller, but to build a measurable and
well-structured multimodal edge-AI system.
32



Smartphone-Controlled Racing System Edge AI Project
Immediate Next Step
The next practical step is to validate the two main input sources independently:
1.
Test Asphalt Legends and record its actual manual keyboard bindings.
2.
Record gyroscope and accelerometer readings while holding the phone horizontally
with both hands.
3.
Test the second phone's camera placement and candidate activation gestures.
These tests will provide the real measurements needed to finalize the control mapping,
communication protocol, and machine learning design.
End of project proposal and technical handover
33





























































