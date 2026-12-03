# Literature Review: RGB-Only Humanoid Navigation Trained in Gaussian-Splat Digital Twins

Working draft for the thesis. Written in plain English with short sentences so that it can be
translated into Ukrainian. All arXiv identifiers and titles were checked against the arXiv API on
29 September 2026. The summaries are based on the abstracts and, where noted, on the full text.

Each entry has three parts:

- **What it does**: the method and the main result.
- **Relevance**: what we take from it.
- **Difference**: how our work differs from it.

---

## 1. Scope and research question

The thesis studies local navigation for the Unitree G1 humanoid robot. The robot uses only one
onboard RGB camera. The navigation policy is trained with reinforcement learning (RL) inside a
photorealistic digital twin of a real warehouse, reconstructed with 3D Gaussian Splatting (3DGS).
The system is hierarchical. A high-level navigator runs at 5 Hz and outputs a velocity command
(forward speed, lateral speed, and turning rate). A frozen low-level walking policy runs at 50 Hz and
tracks this command.

The review covers these areas:

- Section 2: foundations (massively parallel RL and hierarchical legged navigation).
- Section 3: photorealistic real-to-sim simulation with Gaussian Splatting.
- Section 4: visual representations (foundation models and bird's-eye-view lifting).
- Section 5: memory for partially observed navigation and locomotion.
- Section 6: occupancy prediction and spatial maps from cameras.
- Section 7: humanoid navigation and obstacle avoidance.
- Section 8: safety (control barrier functions, safety filters and residual policies).
- Section 9: dynamic obstacles.
- Section 10: navigation foundation models trained on real data.

Section 11 summarises the research gap. Section 12 lists the evaluation practice we follow.

---

## 2. Foundations: parallel RL and hierarchical legged navigation

### 2.1 Proximal Policy Optimization
Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. arXiv:1707.06347.

- **What it does**: PPO is an on-policy actor-critic algorithm. It limits the size of each policy
  update with a clipped objective. It is simple and stable, and it is the default algorithm for
  robot learning in simulation.
- **Relevance**: our navigator is trained with PPO.

### 2.2 Asymmetric actor-critic
Pinto et al., *Asymmetric Actor Critic for Image-Based Robot Learning*, 2017. arXiv:1710.06542.

- **What it does**: the critic receives privileged simulator state, and the actor receives only the
  sensor data available on the real robot. The critic is used only during training, so the extra
  information does not need to exist at deployment.
- **Relevance**: our critic receives a range scan and a route hint that are available only in
  simulation. The actor sees only the camera, proprioception and the goal. This is why a
  "privileged scan" does not break the RGB-only claim.

### 2.3 Learning to walk in minutes
Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*,
CoRL 2021. arXiv:2109.11978.

- **What it does**: trains thousands of simulated legged robots in parallel on one GPU. A flat-ground
  walking policy trains in under four minutes. It also introduces a game-inspired terrain
  curriculum. The policies transfer to the real ANYmal robot.
- **Relevance**: this is the training recipe behind the Isaac Lab velocity-tracking tasks. Our frozen
  G1 walker comes from this family.

### 2.4 RSL-RL
Schwarke et al., *RSL-RL: A Learning Library for Robotics Research*, 2025. arXiv:2509.10771.

- **What it does**: a compact PPO library for GPU-parallel robotics. It supports recurrent
  (LSTM/GRU) policies and distillation.
- **Relevance**: we use rsl_rl 5.5.1. Its recurrent model is the starting point for a memory policy.

### 2.5 Isaac Lab
NVIDIA, *Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning*, 2025.
arXiv:2511.04831.

- **What it does**: the successor to Isaac Gym. It combines GPU physics, photorealistic rendering,
  sensor simulation and domain randomization in one framework.
- **Relevance**: our simulation platform (Isaac Lab 3.0 with Isaac Sim 6.1).

### 2.6 Hierarchical navigation over frozen skills
Hoeller et al., *ANYmal Parkour: Learning Agile Navigation for Quadrupedal Robots*, Science Robotics
2024. arXiv:2306.14874.

- **What it does**: trains separate locomotion skills (walk, jump, climb, crouch). A high-level
  navigation policy then selects and commands these skills. Because the skills are frozen, the
  navigator learns what each skill can do.
- **Relevance**: this is the direct precedent for our split into a frozen walker and a learned
  navigator.

### 2.7 Limits of a velocity interface
Rudin et al., *Advanced Skills by Learning Locomotion and Local Navigation End-to-End*, IROS 2022.
arXiv:2209.12827.

- **What it does**: trains one end-to-end policy that must reach a target within a given time,
  instead of tracking a velocity. The policy can choose its own path and gait.
- **Relevance**: it shows the limit of our design. A velocity command is a good interface on flat
  floors. It is the wrong interface when the gait itself must change (gaps, climbing, crawling).
  This bounds the scope of our thesis to flat indoor floors.

### 2.8 Adaptation and visual locomotion (background)

- Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots*, 2021. arXiv:2107.04034. A policy
  estimates environment properties online from its own history. This is the "teacher with
  privileged information, student with history" pattern.
- Agarwal et al., *Legged Locomotion in Challenging Terrains using Egocentric Vision*, 2022.
  arXiv:2211.07638. The first end-to-end system that climbs stairs and crosses gaps with a single
  front depth camera. The robot must remember terrain that has already left the view.
- Cheng et al., *Extreme Parkour with Legged Robots*, 2023. arXiv:2309.14341. Parkour on a low-cost
  robot with one front depth camera.
- Zhuang et al., *Humanoid Parkour Learning*, 2024. arXiv:2406.10759. End-to-end vision-based
  parkour for a humanoid (jumps, hurdles, gaps).
- Wang et al., *BeamDojo: Learning Agile Humanoid Locomotion on Sparse Footholds*, 2025.
  arXiv:2502.10363. Foothold rewards for polygonal humanoid feet.
- **Relevance**: these works use depth or height maps. Our work uses RGB only. They all show that a
  single forward camera creates a blind zone near the feet, which needs memory.

### 2.9 Domain randomization
Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real
World*, 2017. arXiv:1703.06907.

- **What it does**: randomizes rendering (textures, lighting, camera) so that the real world looks
  like one more variation of the simulation.
- **Relevance**: our image randomizations (brightness, contrast, saturation, colour gain, noise,
  camera pitch and height) follow this idea.

---

## 3. Photorealistic real-to-sim simulation with Gaussian Splatting

### 3.1 3D Gaussian Splatting
Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
arXiv:2308.04079.

- **What it does**: represents a scene as millions of 3D Gaussians. Each has a position, shape,
  opacity and colour. The scene is reconstructed from photos and rendered in real time.
- **Relevance**: the warehouse twin is a Gaussian splat.

### 3.2 gsplat
Ye et al., *gsplat: An Open-Source Library for Gaussian Splatting*, 2024. arXiv:2409.06765.

- **What it does**: a fast, batched CUDA rasterizer for Gaussian splats.
- **Relevance**: our batched renderer for many parallel environments is built on gsplat.

### 3.3 Flexion, Niantic Spatial and NVIDIA (the main baseline)
*Closing the Sim2Real Gap for Humanoids*, Niantic Spatial blog, 20 July 2026.
https://www.nianticspatial.com/blog/flexion-humanoid-real2sim-sim2real

- **What it does**: a humanoid navigation policy is trained in a NuRec Gaussian-splat twin in Isaac
  Sim. The splat is the image, and an invisible mesh is the physics. The policy input is onboard RGB,
  proprioception and a goal in the body frame. The output is a velocity command for a separate
  pretrained walking policy. The reward is for reaching the goal, with penalties for collisions and
  falls.
- **Result**: the RGB policy trained in the splat beat a depth baseline. It reached 97.8% versus
  93.8% success in an easy office and 75.0% versus 70.9% in a harder office (1,024 matched
  rollouts each). It transferred zero-shot to the real robot. RGB policies trained on a plain mesh
  or a synthetic textured office did not match depth.
- **Relevance**: this is the approach we replicate and extend. It is the "Flexion mindset": one RGB
  camera, all learning in simulation, and a photoreal twin of the target site.
- **Difference**: the Flexion policy has no memory, and the write-up does not describe inserted or
  moving obstacles or a safety layer. We add procedural obstacles, obstacle-aware route rewards, a
  memory, and a memory-backed safety filter.

### 3.4 VR-Robo
Zhu et al., *VR-Robo: A Real-to-Sim-to-Real Framework for Visual Robot Navigation and Locomotion*,
2025. arXiv:2502.01536.

- **What it does**: builds a 3DGS digital twin from multi-view images and couples it with mesh-based
  physics. An RL policy learns visual goal tracking with a quadruped from ego-centric RGB and transfers
  to the real world.
- **Relevance**: the first clear demonstration of RGB RL navigation in a 3DGS twin. It also lists
  useful randomizations: camera pose noise, hue changes, blur and an image delay of 0 to 1 step.
- **Difference**: quadruped, goal tracking with no memory and no safety layer.

### 3.5 GaussGym (read in full)
Escontrela et al., *GaussGym: An open-source real-to-sim framework for learning locomotion from
pixels*, 2025. arXiv:2510.15352.

- **What it does**: integrates 3DGS as a renderer in vectorized physics simulators (IsaacGym). It
  exceeds 100,000 steps per second on consumer GPUs. It uses about 2,500 scenes from iPhone scans,
  ARKitScenes, GrandTour and the Veo video generation model.
- **Architecture**: frozen DINOv2 image features and proprioception go into an LSTM encoder. A
  second LSTM outputs actions. An asymmetric critic sees privileged state. A voxel decoder predicts
  coarse 3D occupancy and terrain height from the encoder latent. This is an auxiliary training loss
  only.
- **Rendering details**: images are rendered at the camera rate (10 Hz) while control runs at 50 Hz.
  Motion blur is simulated by blending frames along the camera motion. Camera intrinsics and
  extrinsics are randomized.
- **Ablations**: removing the voxel head, removing DINO, or using fewer scenes all reduce
  performance. With one tenth of the scenes, success on tall stairs drops from 94% to 67%.
- **Limitations stated by the authors**: visual sim-to-real is still unsolved, image latency, no
  dynamic scenes, hand-designed costs, uniform friction, and no evaluation on unseen stairs.
- **Relevance**: the closest method paper. It shows that scene diversity is essential for a
  general policy. It also shows that an occupancy prediction loss helps.
- **Difference**: in GaussGym the occupancy prediction is hidden in the LSTM latent. The policy never
  reads it, and no safety check uses it. The scenes are static. We make the predicted occupancy an
  explicit, odometry-aligned memory. Both the policy and the safety filter read it. We also add
  inserted and moving obstacles.

### 3.6 Habitat-GS
Xia et al., *Habitat-GS: A High-Fidelity Navigation Simulator with Dynamic Gaussian Splatting*, 2026.
arXiv:2604.12626.

- **What it does**: extends Habitat-Sim with a 3DGS renderer and drivable Gaussian human avatars.
  Each avatar is both a visual entity and a navigation obstacle.
- **Relevance**: shows how to add moving people to a splat scene.
- **Difference**: Habitat agents move without legs or physical gait. We use a humanoid with full physics.

### 3.7 ReaDy-Go
Yoo et al., *ReaDy-Go: Real-to-Sim Dynamic 3D Gaussian Splatting Simulation for
Environment-Specific Visual Navigation with Moving Obstacles*, 2026. arXiv:2602.11575.

- **What it does**: adds animated Gaussian-splat humans to a reconstructed static scene. An expert
  planner that replans about every 2 seconds generates demonstrations. A navigation policy is
  trained by imitation for a specific environment.
- **Relevance**: closest work for moving obstacles in a splat twin.
- **Difference**: imitation learning on wheeled robots. We use RL on a humanoid.

### 3.8 SONG
Huang et al., *SONG: A Photorealistic 3D Gaussian Simulation Platform for Benchmarking Social
Navigation*, 2026. arXiv:2607.25219.

- **What it does**: a social-navigation benchmark where scenes and pedestrians are both 3DGS.
  Pedestrian paths come from a large language model. The benchmark measures effectiveness, safety
  and social compliance.
- **Main findings**: vision-based social navigation is far from solved. A safety deficit comes
  before any social etiquette problem. Real-world data matters more than model design.
- **Relevance**: supports our focus on safety first. It is also a possible external benchmark.

### 3.9 Splat-Nav
Chen et al., *Splat-Nav: Safe Real-Time Robot Navigation in Gaussian Splatting Maps*, 2024.
arXiv:2403.02751.

- **What it does**: plans safe polytope corridors directly in a Gaussian splat map, and localizes
  the robot from RGB against the splat.
- **Relevance**: shows that the splat itself can serve as a map for safety and localization.
- **Difference**: classical planning in a known map, not a learned policy.

---

## 4. Visual representations

### 4.1 DINOv2
Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023. arXiv:2304.07193.

- **What it does**: self-supervised vision transformer features that work well without fine-tuning.
- **Relevance**: our image encoder is frozen DINOv2-S. It gives pooled patch features plus the global
  (CLS) token, reduced with PCA to 448 numbers per frame. GaussGym also shows that removing DINO
  hurts.

### 4.2 DINOv3
Siméoni et al., *DINOv3*, 2025. arXiv:2508.10104.

- **What it does**: the next generation of DINO, with stronger dense (per-patch) features.
- **Relevance**: a planned upgrade. It needs bf16 instead of fp16 inference, and a new PCA fit.
  Comparing DINOv2 and DINOv3 is a clean ablation.

### 4.3 Lift, Splat, Shoot
Philion and Fidler, *Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly
Unprojecting to 3D*, ECCV 2020. arXiv:2008.05711.

- **What it does**: lifts each image into a frustum of features with a learned depth distribution,
  then "splats" the features into a bird's-eye-view (BEV) grid. It works for any camera rig.
- **Relevance**: the standard design for lifting camera features into a top-down grid. Our hazard
  lifter follows this idea with a single camera and known camera pose.

### 4.4 SILICA: glass segmentation and depth

- **Paper**: R. et al., *SILICA: Repurposing Diffusion Priors for Joint Glass Segmentation and Depth
  Estimation*, 2026. arXiv:2607.24249.
- **What it does**: repurposes a diffusion prior to predict glass masks and corrected depth together
  from images, and feeds the result into mapping (RTAB-Map) and navigation on a wheelchair.
- **Relevance**: transparent surfaces break depth sensors but are partly visible in RGB. This is an
  argument for RGB-based hazard perception and a scenario (glass doors, plastic wrap, reflective floors)
  that a warehouse test set should include.
- **Difference**: perception module only; wheeled platform.

---

## 5. Memory for partial observability

A single forward camera cannot see the ground near the feet. On our G1 (camera at about 1.3 m,
tilted down 15 degrees), a 0.5 m crate leaves the image about 0.8 m before contact. Without
memory, the policy forgets the crate and trips. The works below address this problem.

### 5.1 Neural Volumetric Memory
Yang et al., *Neural Volumetric Memory for Visual Locomotion Control*, CVPR 2023. arXiv:2304.01201.

- **What it does**: a single forward depth camera. Feature volumes from past frames are moved into
  the current ego-centric frame and combined. The memory respects SE(3) motion (3D rotation and
  translation).
- **Relevance**: the main precedent for a geometric, ego-motion-aligned memory.
- **Difference**: depth input, locomotion only. We use RGB and navigation.

### 5.2 LF2WB
Luo et al., *Look Forward to Walk Backward: Efficient Terrain Memory for Backward Locomotion with
Forward Vision*, 2026. arXiv:2603.03138.

- **What it does**: writes a compact associative memory from forward depth while walking forward,
  and reads it to walk backward without rear vision. The update uses a delta rule. The memory has a
  fixed size and constant cost per step, so it runs on small onboard computers.
- **Relevance**: shows that memory can cover regions the camera no longer sees.
- **Difference**: depth input, locomotion only.

### 5.3 KiVi
Li et al., *KiVi: Kinesthetic-Visuospatial Integration for Dynamic and Safe Egocentric Legged
Locomotion*, 2025. arXiv:2509.23650.

- **What it does**: separates proprioception (a stable backbone) from vision (terrain and obstacles)
  and fuses them with memory-enhanced attention. It is robust to visual noise and occlusion.
- **Relevance**: supports keeping proprioception as a fallback when vision is unreliable.
- **Difference**: quadruped locomotion with depth.

### 5.4 REAL
Liu et al., *REAL: Robust Extreme Agility via Spatio-Temporal Policy Learning and Physics-Guided
Filtering*, 2026. arXiv:2603.17653.

- **What it does**: parkour under sensor corruption. A cross-modal teacher is distilled into a
  student with a FiLM-modulated Mamba backbone. The student filters visual noise and builds a
  short-term terrain memory that covers the blind zone before obstacles.
- **Relevance**: evidence that temporal memory handles blind zones of about 1 m, which matches our
  crate problem.

### 5.5 TrackEverything (read in full)
Jain et al., *TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene
Representations*, 2026. arXiv:2609.30222.

- **What it does**: represents a video as persistent 3D point tracks in world coordinates. At the
  borders of sliding windows, co-located tracks are merged by voxelization. This stops repeated
  views of the same surface from piling up. Each point is classified as static or dynamic.
- **Relevance**: the idea of a persistent, de-duplicated world memory, and of separating static and
  dynamic points. It inspired our memory design.
- **Difference**: an offline vision method, not a control policy. Code was not yet released at the
  time of writing.

### 5.6 RAVEN (visuo-spatio-temporal memory)
Hu et al., *RAVEN: Long-Horizon Reasoning & Navigation with a Visuo-Spatio-Temporal Memory*, 2026.
arXiv:2606.25206.

- **What it does**: stores visual embeddings with pose and time in a vector database, grounded in a
  spatial map. It answers questions and navigates to language goals on a Go1 quadruped.
- **Relevance**: shows that raw visual embeddings (no captions) work as long-term memory.
- **Difference**: high-level semantic memory for question answering, not low-level obstacle
  avoidance. Note that another paper also uses the name RAVEN (Section 7.5).

---

## 6. Occupancy prediction and spatial maps from cameras

### 6.1 Active Neural SLAM
Chaplot et al., *Learning to Explore using Active Neural SLAM*, ICLR 2020. arXiv:2004.05155.

- **What it does**: a modular system. A learned mapper estimates an ego-centric occupancy map and the
  agent pose from RGB. The maps are combined over time into a global top-down map. A global policy
  picks goals, a planner finds a path, and a local policy follows it.
- **Relevance**: the oldest clear precedent for "RGB to predicted occupancy map to navigation".
- **Difference**: wheeled agents in Habitat with discrete actions. No legged motion, no gait-induced
  camera shake, no safety layer, and no photoreal twin of a real site.

### 6.2 Occupancy Anticipation
Ramakrishnan et al., *Occupancy Anticipation for Efficient Exploration and Navigation*, ECCV 2020.
arXiv:2008.09285.

- **What it does**: predicts occupancy also in regions that are not yet visible, from RGB-D or RGB,
  and aggregates these predictions over time. It adds a reward for correct map registration. It won
  the 2020 Habitat PointNav Challenge.
- **Relevance**: the idea of a reward for improving map quality. We adapt it as an "active
  perception" reward that makes the robot look before it steps.

### 6.3 Auxiliary tasks for navigation
Ye et al., *Auxiliary Tasks Speed Up Learning PointGoal Navigation*, 2020. arXiv:2007.04561.

- **What it does**: self-supervised auxiliary tasks (for example, predicting the action between two
  frames) make PointNav learning much more sample-efficient.
- **Relevance**: supports training the navigator with an extra occupancy prediction loss.

### 6.4 EmbodiedOcc
Wu et al., *EmbodiedOcc: Embodied 3D Occupancy Prediction for Vision-based Online Scene
Understanding*, 2024. arXiv:2412.04380.

- **What it does**: builds a global 3D occupancy map online from monocular RGB. The memory is a set
  of 3D semantic Gaussians with a confidence value. They are updated where the agent looks.
- **Relevance**: shows that monocular RGB can support an explicit, confidence-aware memory indoors.
- **Difference**: perception only. No control policy.

### 6.5 OneOcc
Shi et al., *OneOcc: Semantic Occupancy Prediction for Legged Robots with a Single Panoramic Camera*,
CVPR 2026. arXiv:2511.03571.

- **What it does**: vision-only panoramic semantic occupancy for legged and humanoid robots. It
  includes a module that corrects for gait-induced body shake without extra sensors.
- **Relevance**: shows that camera shake from walking is a real problem for occupancy prediction, and
  that it can be compensated.
- **Difference**: perception only, panoramic camera.

### 6.6 Humanoid Occupancy
Cui et al., *Humanoid Occupancy: Enabling A Generalized Multimodal Occupancy Perception System on
Humanoid Robots*, 2025. arXiv:2507.20217.

- **What it does**: a full perception system for humanoids with LiDAR and six cameras fused into a
  grid of occupancy and semantics. Includes a sensor layout and the first panoramic occupancy dataset
  for humanoids.
- **Relevance**: argues that occupancy is the right representation for humanoids.
- **Difference**: many sensors and no learned navigation policy. We use one RGB camera.

### 6.7 Monocular depth teacher-student in Isaac Lab
Finke et al., *Learning Vision-Based Omnidirectional Navigation: A Teacher-Student Approach Using
Monocular Depth Estimation*, 2026. arXiv:2603.01999.

- **What it does**: a teacher with privileged 2D LiDAR is trained with PPO in Isaac Lab. It is
  distilled into a student that uses monocular depth from four RGB cameras (fine-tuned Depth
  Anything V2). The student outperforms the LiDAR teacher on low and overhanging obstacles, in
  simulation and on a real wheeled robot.
- **Relevance**: evidence that RGB-based geometry can beat a 2D LiDAR on low obstacles, which are
  exactly our crates. It is also a template for teacher-student training in Isaac Lab.
- **Difference**: wheeled robot, four cameras, explicit depth network.

### 6.8 Elevation mapping for humanoid stairs
Jiang et al., *Omnidirectional Humanoid Locomotion on Stairs via Unsafe Stepping Penalty and Sparse
LiDAR Elevation Mapping*, 2026. arXiv:2603.07928.

- **What it does**: a G1 climbs stairs forward, sideways and backward. A rolling LiDAR elevation map
  uses confidence that decays over space and time. A "self-protection zone" keeps the area under the
  robot from being overwritten, because the sensor cannot see it. A U-Net refines the map. A dense
  penalty acts before an unsafe foot contact: it checks the nearest obstacle in a 30 degree cone
  along the foot motion, and edges under the foot.
- **Result**: near-100% safe stepping in simulation, and a 407.9 m outdoor walk on the real robot.
- **Relevance**: two ideas we transfer to RGB. First, a protected zone in memory near the feet.
  Second, a dense pre-contact foot penalty used as a training reward only.
- **Difference**: LiDAR and 2.5D terrain for locomotion. We use RGB for navigation.

### 6.9 Perceptive Internal Model
Long et al., *Learning Humanoid Locomotion with Perceptive Internal Model*, 2024. arXiv:2411.14386.

- **What it does**: humanoid locomotion from continuously updated elevation maps around the robot,
  trained with ground-truth heights in simulation.
- **Relevance**: the standard baseline for perceptive humanoid locomotion.

### 6.10 Gallant
Ben et al., *Gallant: Voxel Grid-based Humanoid Locomotion and Local-navigation across 3D Constrained
Terrains*, 2025. arXiv:2511.14625.

- **What it does**: voxelized LiDAR is the input. A 2D CNN groups the voxel grid by height layers and
  feeds the policy, end to end. It covers humanoid locomotion and local navigation in 3D constrained
  spaces.
- **Relevance**: the closest humanoid work that uses a voxel or occupancy grid as a policy input.
  Our height classes (trip level, body level, overhead) are a 2D version of the same idea.
- **Difference**: LiDAR input. We predict the grid from RGB.

### 6.11 TAGA
Li et al., *TAGA: Terrain-aware Active Gaze Learning for Generalizable Agile Humanoid Locomotion*,
2026. arXiv:2606.05880.

- **What it does**: the policy learns to attend to the most informative regions of the height scan,
  much like humans look at the ground ahead.
- **Relevance**: closest to our "look before stepping" reward.
- **Difference**: attention over a height scan for locomotion. Our version changes where the robot
  moves so that the camera sees the route.

---

## 7. Humanoid navigation and obstacle avoidance

### 7.1 HumanoidPF
Xue et al., *Collision-Free Humanoid Traversal in Cluttered Indoor Scenes*, 2026. arXiv:2601.16035.

- **What it does**: the Humanoid Potential Field encodes collision-free motion directions for each
  body part. It is used as an observation and as a dense reward. Scenes mix crops of real indoor
  scans with procedural obstacles. The authors report a very small sim-to-real gap, and the real
  robot uses LiDAR-based mapping.
- **Relevance**: the idea of distance to obstacles per body part, especially the feet, as a training
  reward. It also supports mixing real scans with procedural obstacles, as we do.
- **Difference**: LiDAR and whole-body skills. We use RGB and a frozen walker.

### 7.2 LP-NavOA
Luo et al., *LP-NavOA: Integrated Local Navigation and Obstacle Avoidance for Humanoid Robots under
Limited Perception*, 2026. arXiv:2606.23249.

- **What it does**: a PPO walking backbone with short raycasts is trained first and then frozen. A
  recurrent local planner is distilled from A* and waypoint teachers. It overwrites only the heading
  command. No global map is used at deployment.
- **Relevance**: a frozen walker plus a recurrent planner is very close to our structure. It shows
  that recurrence helps recover the goal after an obstacle hides it.
- **Difference**: range sensing (raycasts) and imitation. We use RGB and RL.

### 7.3 RoM-Nav
Compton et al., *Learning Safe Humanoid Navigation from Reduced Order Models*, 2026.
arXiv:2609.19272.

- **What it does**: a navigation policy is first trained on reduced-order dynamics with 3D LiDAR. It
  then kickstarts a full humanoid policy with a frozen walker in the loop. A Poisson safety filter on
  the navigation output handles out-of-distribution obstacles. On a real G1, it covers more than
  100 m of path and 10 m of vertical displacement, over several floors.
- **Relevance**: the same hierarchy (frozen walker, learned navigator, safety filter) on the same
  robot. It is a strong baseline for long routes.
- **Difference**: LiDAR. We use one RGB camera.

### 7.4 TANGO
Li et al., *TANGO: Humanoid Navigation in Cluttered Environments with a Whole-Body
Vision-Language-Action Model*, 2026. arXiv:2609.09158.

- **What it does**: predicts 29-DoF joint actions from language and ego-centric RGB for whole-body
  traversal of clutter. It is trained fully in simulation using planned and edited whole-body motion.
- **Relevance**: it uses a forward camera and a downward camera. The downward camera is a hardware
  answer to the blind zone near the feet, and our memory is the software answer.
- **Difference**: whole-body vision-language-action model. We keep a frozen walker and a velocity
  interface.

### 7.5 RAVEN (visibility-graph planning)
Hou et al., *RAVEN: Reinforcement-Adaptive Visibility-Graph Planning for Robust Humanoid Navigation
with Collision-Free MPC*, 2026. arXiv:2607.15701.

- **What it does**: RL changes the obstacle inflation of a classical visibility-graph planner. A
  collision-free MPC tracks the resulting path. It is trained under realistic delay and noise.
- **Relevance**: shows that learning how much margin to keep around obstacles helps against delay and
  tracking error. This relates to our soft cost zone around boxes.
- **Difference**: a classical planner with known obstacles. We learn from RGB.

### 7.6 PASSAGE
Ma et al., *PASSAGE: Scaling Scene-Aligned Motion Learning for Perceptive Humanoid Traversal in
Cluttered Environments*, 2026. arXiv:2609.18732.

- **What it does**: 100 hours of human motion capture across 1,500 cluttered scenes. A flow-matching
  planner creates short references from a multi-layer elevation map. A perceptive whole-body tracker
  executes them.
- **Relevance**: shows the value of many scenes for generalization.
- **Difference**: motion capture and elevation maps for whole-body motion.

### 7.7 MIF
Jiang et al., *Learning to Evolve: Multi-modal Interactive Fields for Robust Humanoid Navigation in
Dynamic Environments*, RSS 2026. arXiv:2605.21935.

- **What it does**: a mapping system for humanoids. It combines a confidence-aware semantic 3DGS map
  that suppresses blur from walking, a topological spatial memory, and a geometry field for safe
  manipulation poses. A discrepancy score separates real scene changes from false changes caused by
  walking.
- **Relevance**: shows how to update a memory only where the scene really changed. This relates to
  our evidence-based forgetting.
- **Difference**: a mapping and scene-graph system, not an RL policy.

### 7.8 GuideWalk

- **Paper**: Han et al., *GuideWalk: Learning Unified Autonomous Navigation and Locomotion for Humanoid
  Robots across Versatile Terrains*, 2026. arXiv:2606.10449.
- **What it does**: one end-to-end humanoid policy for navigation on varied terrain. A navigation
  module gives explicit velocity guidance that separates obstacle avoidance from terrain, a composite
  teacher (goal-directed commands plus a terrain-adaptive locomotion teacher) is distilled into one
  policy, and RL fine-tuning with an auxiliary behaviour-cloning loss refines it.
- **Relevance**: the main alternative to our frozen flat-ground walker once terrain (ramps, steps,
  stairs) is added. It shows that navigation and terrain locomotion can be merged by distillation
  rather than training from scratch.
- **Difference**: height-map style terrain perception, not RGB-only; no splat twin.

### 7.9 ASCENT: floor-aware multi-floor navigation

- **Paper**: Gong et al., *Stairway to Success: An Online Floor-Aware Zero-Shot Object-Goal Navigation
  Framework via LLM-Driven Coarse-to-Fine Exploration*, 2025. arXiv:2505.23019.
- **What it does**: object-goal navigation across floors without a prebuilt map. It keeps one
  top-down (BEV) map per floor with stair-aware obstacle mapping, models which stairs connect which
  floors, and uses an LLM to decide which floor to explore. On a stair it follows a waypoint 0.8 m
  ahead so the robot keeps moving. Tested on HM3D and MP3D and on a real quadruped.
- **Relevance**: the clearest design for multi-level maps: separate per-floor BEV maps plus a
  topological layer for stairs, instead of one merged map. Our ego-centric BEV memory could be kept per
  floor in the same way.
- **Difference**: RGB-D, modular, with an LLM planner; the stair traversal is left to a quadruped
  point-goal policy.

---

## 8. Safety: barrier functions, filters and residual policies

### 8.1 Control Barrier Functions
Ames et al., *Control Barrier Functions: Theory and Applications*, ECC 2019. arXiv:1903.11199.

- **What it does**: a barrier function h(x) is positive in safe states. A controller that keeps the
  rate of change of h above a bound keeps the system safe. A safety filter changes a nominal command
  as little as possible to satisfy this condition.
- **Relevance**: the theory behind our safety filter.

### 8.2 CBF-RL
Yang et al., *CBF-RL: Safety Filtering Reinforcement Learning in Training with Control Barrier
Functions*, 2025. arXiv:2510.14959.

- **What it does**: applies the CBF safety filter during training and adds a CBF term to the reward.
  The policy learns the safety constraint, so it can be deployed without a runtime filter. It is
  demonstrated on a G1.
- **Relevance**: fixes a problem we observed: "the policy pushes, the filter blocks, the episode times
  out". Training with the filter teaches the policy to avoid needing it.

### 8.3 PAC-MAN
Yang et al., *PAC-MAN: Perception-Aware CBF-RL for Whole-Body Safety in Humanoid Dodgeball*, 2026.
arXiv:2607.28623.

- **What it does**: CBF-RL with realistic onboard sensing. The deployed policy sees the ball only as
  segmented depth from a head camera. Training uses barrier guidance for every body link.
- **Relevance**: shows CBF-RL with onboard perception on a humanoid.
- **Difference**: depth, dodgeball. We use RGB and navigation.

### 8.4 LIMBO
Gonzales et al., *LIMBO: Learning and Internalizing Model-Free Barrier Objectives for Agile and Safe
Whole-Body Control*, 2026. arXiv:2609.22075.

- **What it does**: learns a state-action barrier function from black-box transitions around a frozen
  base controller. It then distils it into the task policy, so no online filter is needed.
  Demonstrated on a 29-DoF humanoid.
- **Relevance**: a model-free way to build the barrier when a hand-written one is hard to design.

### 8.5 ResSafe
Qu et al., *ResSafe: Learning Safety Filtering with Residual Reinforcement Learning for Humanoids*,
2026. arXiv:2609.15988.

- **What it does**: a nominal policy optimises only the task. A residual policy learns safety
  corrections on top. This gives a better performance-safety trade-off without tuning many competing
  reward terms.
- **Relevance**: an alternative design. A residual safety policy could sit on top of our frozen
  navigator.

---

## 9. Dynamic obstacles

### 9.1 Moving obstacles in splat twins

Most splat-based training uses static scenes, and GaussGym lists this as a limitation. Habitat-GS,
ReaDy-Go and SONG (Section 3) add moving splat humans, but for wheeled agents or for imitation.
MIF (Section 7.7) handles scene changes in mapping. TrackEverything (Section 5.5) separates static
and dynamic points. None of these train an RL humanoid navigator from RGB with moving obstacles in a
splat twin.

### 9.2 H2INT: pedestrians that react to the robot

- **Paper**: Shen et al., *Human-Human & Human-Robot Interaction Transformer (H2INT) for Robot
  Navigation in Dense and Uncertain Crowds*, 2026. arXiv:2609.05300.
- **What it does**: trains an RL crowd navigator in which pedestrians change their motion in response
  to the robot, and how strongly each pedestrian responds varies. The responsiveness is hidden from the
  policy, which must infer it from relative positions. A two-stage transformer encodes human-human and
  human-robot relations, and a curriculum makes pedestrians less responsive over training.
- **Relevance**: our moving workers are either "attentive" (they stop for the robot) or ignore it, and
  the policy is not told which. This is the same idea in a simple form. The curriculum (start with
  polite pedestrians, end with indifferent ones) is directly usable.
- **Difference**: H2INT observes pedestrian positions as vectors (wheeled robot, sparse state input).
  We see people only through one RGB camera and remember them in an image-feature memory.

### 9.3 PRISM: inferring interaction style

- **Paper**: Chen et al., *PRISM: Predictive Representation of Interaction Style and Motion for Social
  Robot Navigation*, 2026. arXiv:2609.18125.
- **What it does**: infers a latent "interaction trait" for each pedestrian from watching
  human-human interactions (transformer trained with a Rank-N-Contrast loss), and gives the trait plus
  a stability score to the navigation policy. This lowers collisions in randomized crowd simulation.
- **Relevance**: supports the claim that people differ in how they react and that a policy benefits
  from estimating it. Our policy has to do this implicitly from images.
- **Difference**: trajectory input, crowd simulator, no legged robot.

### 9.4 Proxemics-based reward

- **Paper**: Soualhi et al., *Towards Socially Compliant Navigation in Deep Reinforcement Learning via
  Proxemics-Based Reward Modeling*, 2026. arXiv:2608.12917.
- **What it does**: models each person's personal space as a radial Gaussian-mixture field based on
  Hall's proxemics, and adds a dense robot-centric cost over the field of view as an RL reward. Social
  metrics improve without losing task efficiency across several DRL backbones.
- **Relevance**: our proximity penalty treats a person like a box. A personal-space reward is a
  small, well-motivated change for the moving workers (keep more distance from people than from pallets).
- **Difference**: reward design only; wheeled robot with state input.

### 9.5 Optimal-horizon social navigation

- **Paper**: Shi et al., *Optimal-Horizon Social Robot Navigation in Heterogeneous Crowds*, 2026.
  arXiv:2603.00507.
- **What it does**: an RL policy picks the prediction horizon of an MPC controller online, based on
  pedestrian cooperation attributes inferred by a spatio-temporal transformer. Reports fewer collisions
  and less "frozen robot" behaviour in partially observable crowds.
- **Relevance**: names the frozen robot problem (the robot stops because every path looks unsafe),
  which our policy can also show when a person walks head-on. Worth measuring as a timeout subset.
- **Difference**: MPC with learned horizon; wheeled robot.

### 9.6 EgoNav: humanoid navigation learned from human data

- **Paper**: Wang et al., *Learning Humanoid Navigation from Human Data*, 2026. arXiv:2604.00416.
- **What it does**: learns a diffusion model of future paths purely from human walking data. It
  conditions on a 360° egocentric visual memory (colour, depth and semantics from DINOv2 + Mask2Former)
  and frozen DINOv3 video features. It is deployed zero-shot on a Unitree G1: 1.1 km over 37.5 min,
  over 96% autonomous, including pedestrians, doors and glass walls.
- **Relevance**: the closest humanoid system with an egocentric visual memory and DINO features, and it
  reports that DINOv3 appearance features matter most in dynamic and glass scenes. It supports both
  our memory design and a switch to DINOv3.
- **Difference**: imitation from human data with RGB-D, a panorama memory in image space, and a
  receding-horizon controller. We use RL in a splat twin, one RGB camera, and a metric top-down memory.

### 9.7 Hand-Eye Autonomous Delivery

- **Paper**: Chen et al., *Hand-Eye Autonomous Delivery: Learning Humanoid Navigation, Locomotion and
  Reaching*, 2025. arXiv:2508.03068.
- **What it does**: learns humanoid navigation from egocentric human video (Aria glasses), aligning the
  human view to the robot camera with undistortion and a homography, and couples it with locomotion
  and reaching.
- **Relevance**: an alternative data source (human video) to simulation, and a concrete recipe for
  matching camera placement between embodiments, which relates to our camera randomization.
- **Difference**: imitation from human data, no RL, no inserted obstacles.

### 9.8 Moving obstacles in this thesis

Two workers and a small warehouse robot (AMR) walk the aisles of the splat twin along geodesic
routes, head-on or crossing the robot's route. Half of them stop for the robot and half ignore it,
and they slide around static boxes. They are drawn into the RGB camera, collide physically, and
appear in the critic's privileged scan and the proximity penalties, but not in the route used for the
progress reward. The memory assumes a static world, so a person who leaves the view stays where they
were last seen until that area is seen again; the per-cell confidence decay limits how long this lasts.

---

## 10. Other navigation foundation models (context)

- Shah et al., *ViNT: A Foundation Model for Visual Navigation*, 2023. arXiv:2306.14846. A
  transformer trained on many navigation datasets with a general goal-reaching objective.
- Sridhar et al., *NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration*, 2023.
  arXiv:2310.07896. One diffusion policy for goal-reaching and exploration.
- Wijmans et al., *DD-PPO: Learning Near-Perfect PointGoal Navigators from 2.5 Billion Frames*, 2019.
  arXiv:1911.00357. Shows that PointGoal navigation can be solved with very large-scale RL.
- **Relevance**: these learn from real data, mostly on wheeled robots. They are the "universal"
  alternative to simulation training. Our universality argument instead relies on many scenes,
  camera randomization and an interface that does not depend on the walker.

---

## 11. Research gap and positioning

The table summarises the closest works. "Memory" means an explicit memory that the policy reads.

| Work | Robot | Sensor at deployment | Learning | Memory | Safety layer | Moving obstacles |
|---|---|---|---|---|---|---|
| Flexion / Niantic (2026) | humanoid | RGB | RL in 3DGS | no | not described | not described |
| VR-Robo (2025) | quadruped | RGB | RL in 3DGS | no | no | no |
| GaussGym (2025) | quadruped, humanoid | RGB | RL in 3DGS | LSTM + auxiliary occupancy loss | no | no |
| ReaDy-Go (2026) | wheeled | RGB | imitation in 3DGS | no | no | yes |
| Active Neural SLAM (2020) | wheeled | RGB | modular | predicted map | no | no |
| NVM (2023), LF2WB (2026) | quadruped | depth | RL | yes | no | no |
| LP-NavOA (2026) | humanoid | raycasts | imitation | recurrent | command filter | no |
| RoM-Nav (2026) | humanoid | LiDAR | RL | no | Poisson filter | no |
| HumanoidPF (2026) | humanoid | LiDAR | RL | no | no | no |
| Stairs, 2603.07928 (2026) | humanoid | LiDAR | RL | elevation map | reward only | no |
| EgoNav (2026) | humanoid | RGB-D | imitation from human data | 360° image memory | no | yes (real) |
| H2INT (2026) | wheeled | pedestrian states | RL | recurrent | no | yes, reactive |
| **This thesis** | humanoid | **RGB** | RL in 3DGS | **ego-centric feature map** | **filter on same map** | **yes: people, AMR** |

**Gap.** No published work that we found trains a humanoid navigator that meets all of these
conditions:

1. it uses only one RGB camera at deployment;
2. it predicts a top-down hazard map from the camera, supervised by exact labels from the splat twin,
   and aligns it over time with odometry;
3. the RL policy and the safety filter both read the same map;
4. it is trained with inserted and later moving obstacles;
5. it is tested for generalization to held-out scenes and camera placements.

Parts of this exist separately. Monocular occupancy mapping exists (Active Neural SLAM, EmbodiedOcc).
Occupancy as an auxiliary loss exists (GaussGym). Depth memories exist (NVM, LF2WB). Humanoid safety
filters exist (CBF-RL, RoM-Nav). The contribution is the combination, the humanoid setting with a
blind zone near the feet, and the shared use of the map for control and safety.

**Honest limits.** A monocular hazard map will be least accurate far from the robot. The memory
depends on odometry, which drifts. The frozen walker limits us to flat floors. This related-work
survey must be repeated just before submission because the field moves quickly.

### 11.1 Scenario coverage

Scenarios that recent humanoid navigation work handles, and where this thesis stands.

| Scenario | Seen in | This thesis |
|---|---|---|
| Static clutter on the route | Flexion, TANGO, PASSAGE | done: pallets, carton stacks, crates, poles |
| Small, low obstacles near the feet | TANGO (stride), PASSAGE | done: cartons, totes, bollards; blind zone handled by memory |
| Moving people | EgoNav, H2INT, PRISM | done: workers, half of them yield |
| Other robots | (multi-robot RL, not humanoid-specific) | AMR stand-in; robots seeing each other planned |
| Long routes | RoM-Nav (100 m), EgoNav (1 km total) | 2-16 m; longer needs a global route or waypoints |
| Narrow passages, sideways stepping | TANGO, PASSAGE, RAVEN | partly: box pairs can form gaps; no sideways gait skill |
| Stepping over, ducking under | TANGO, PASSAGE | no: frozen velocity walker, no overhead obstacles |
| Stairs and multi-floor | RoM-Nav, 2603.07928, ASCENT, GuideWalk | no: needs a terrain walker and 3D scene physics |
| Glass and reflective surfaces | EgoNav, SILICA | not tested; RGB features may help (EgoNav) |
| Lighting changes | TANGO (limitation) | photometric randomization only |
| Doors (waiting, passing) | EgoNav | no |

Stairs and multi-floor maps are the largest step. They need (1) a walker trained on stairs instead of
the frozen flat-ground walker (GuideWalk, RoM-Nav), (2) scene geometry with real heights in physics
instead of a flat plane plus box colliders, and (3) per-floor memories with a stair topology on top
(ASCENT). The splat twin used here is a single-floor warehouse, so this would also need a new capture.

---

## 12. Evaluation practice

- **Success weighted by Path Length (SPL)**: Anderson et al., *On Evaluation of Embodied Navigation
  Agents*, 2018. arXiv:1807.06757. SPL is success multiplied by the ratio of the shortest path to the
  path taken. We compute the shortest path around the inserted boxes (box-aware route).
- **Matched rollouts**: as in the Flexion write-up, we evaluate all policies on the same 1,024
  start-goal pairs.
- **Outcome rates**: success, collision, fall and timeout, reported separately.
- **Planned additional metrics**: trip rate on low obstacles, an out-of-view subset (obstacles that
  leave the view before contact), crossings with moving boxes, held-out scene and held-out camera
  results, and the number of safety-filter interventions.

---

## 13. Deployment readiness and improvement options (October 2026)

This section was written after watching the policy in the GUI and reviewing what would block
running it on the real G1. Section 13.1 audits our own pipeline. Sections 13.2 to 13.12 are the
papers (and one manual) that inform each point.

### 13.1 What in our pipeline does not exist on the real robot

- **True body velocity.** Both the frozen walker (Isaac Lab `G1FlatEnvCfg`) and our navigator observe
  `base_lin_vel`. A real G1 has no sensor for it. It must come from an estimator, or both policies
  must be retrained without it (see 13.11).
- **True pose for the memory.** The BEV memory is warped by the simulator's root pose plus noise. On
  the robot it needs odometry. The G1's head lidar with FAST-LIO, as used in 13.10, or learned leg
  odometry (13.9) are the options. The thesis claim stays "RGB-only policy": odometry is not a policy
  input, it only moves the memory.
- **The walker itself.** The Isaac Lab flat walker has not been validated on hardware. The options are
  Unitree's built-in velocity controller (the navigator already outputs vx, vy, wz) or an Isaac Lab
  teacher-student walker (13.11). Either way, the simulated walker must respond like the real one
  (delay, acceleration), or the navigator learns timings that do not hold.
- **Camera appearance.** The splat images must look like the real camera's: colour and exposure
  (13.3), plus the motion blur of a walking head (GaussGym, section 3.5).
- **Compute.** A DINOv2 ViT-S/14 forward pass takes about 23 ms on a Jetson Orin with TensorRT FP16
  (public TensorRT issue #4348). NVIDIA's NV-DINOv2 card lists 31.6 images/s at batch 16 on an Orin NX
  16 GB. So a 5 Hz navigator fits onboard; the 32×32 CNN and the memory warp are negligible.
- **Evaluation noise.** The same checkpoint on the same 120 routes gave 73.3% and 81.7% success. GPU
  physics is not bit-reproducible and moving agents amplify small differences. Comparisons need
  several seeds and confidence intervals (13.12).

### 13.2 NavGSim

- **Paper**: Liu et al., *NavGSim: High-Fidelity Gaussian Splatting Simulator for Large-Scale
  Navigation*, 2026. arXiv:2603.15186.
- **What it does**: a hierarchical 3DGS simulator for scenes of hundreds of square metres. It extracts
  the walkable area directly from the Gaussians ("slices") and trains a VLA navigation model. The model
  runs on a real Unitree Go2 from a front RGB camera, with inference on a remote A100 at 8 Hz.
- **Relevance**: large-scene splat navigation with real transfer, and a second example (after TANGO)
  of off-board inference over the network as a deployment shortcut.
- **Difference**: imitation of planner trajectories with a VLA on a quadruped; we use RL with a frozen
  humanoid walker and a metric memory.

### 13.3 LEGS

- **Paper**: Kim et al., *LEGS: Fine-Tuning Teleop-Free VLAs for Humanoid Loco-manipulation in an
  Embodied Gaussian Splatting World*, 2026. arXiv:2606.01458.
- **What it does**: composites a mesh foreground (robot, objects) over a 3DGS background. A
  deterministic two-stage colour calibration aligns the render to the robot's real camera. Policies
  trained only on this data transfer zero-shot to a real Unitree G1 and match teleoperation data.
- **Relevance**: the same splat-plus-mesh compositing we use for boxes and people, validated on a real
  G1. The colour calibration step is cheap and directly applicable to our camera.
- **Difference**: loco-manipulation with VLAs and procedural demonstrations; not navigation, no RL.

### 13.4 EmbodiedSplat

- **Paper**: Chhablani et al., *EmbodiedSplat: Personalized Real-to-Sim-to-Real Navigation with
  Gaussian Splats from a Mobile Device*, 2025. arXiv:2509.17430.
- **What it does**: reconstructs the deployment scene from an iPhone capture and fine-tunes a
  navigation policy inside it. It gains 20–40 points of real success over zero-shot policies, and sim
  and real success correlate at 0.87–0.97.
- **Relevance**: evidence that training in a splat twin of the actual deployment site predicts and
  improves real performance, which is our premise for the Linden warehouse.
- **Difference**: Habitat image-goal navigation with a wheeled agent, not a humanoid.

### 13.5 State-to-visual DAgger vs visual RL

- **Paper**: Mu et al., *When Should We Prefer State-to-Visual DAgger Over Visual Reinforcement
  Learning?*, 2024. arXiv:2412.13662.
- **What it does**: compares training a privileged state teacher with RL and distilling it into a
  visual student (DAgger) against RL directly from pixels. DAgger wins on hard tasks and in wall-clock
  time, but not always in sample efficiency or on easy tasks.
- **Relevance**: our navigator is RL from pixels, the costly case. A privileged teacher (geodesic
  direction, true obstacles) distilled into the RGB + memory student is the standard alternative.
- **Difference**: generic benchmark study, no navigation memory.

### 13.6 Distillation-PPO

- **Paper**: Zhang et al., *Distillation-PPO: A Novel Two-Stage Reinforcement Learning Framework for
  Humanoid Robot Perceptive Locomotion*, 2025. arXiv:2503.08299.
- **What it does**: the student's loss mixes imitation of the privileged teacher's actions with the
  PPO loss. The student imitates the teacher but keeps exploring with RL, which closes the gap that
  pure behaviour cloning leaves. Deployed on a humanoid.
- **Relevance**: the recipe we would use for a teacher-student version of our navigator, because pure
  DAgger students drift when they cannot see what the teacher sees.
- **Difference**: perceptive locomotion on terrain, not navigation.

### 13.7 Distilled RGB-only CBF safety filter

- **Paper**: Yoo et al., *Distilling Privileged Control Barrier Functions into RGB-Only Safety Filters
  for Dynamic Visual Navigation*, 2026. arXiv:2609.36520.
- **What it does**: trains a CBF teacher on true robot and obstacle states in a dynamic real-to-sim
  Gaussian-splat environment, then distils it into a student. The student maps a short RGB history,
  the robot velocity and the nominal command to a safe command. The teacher only uses obstacles
  visible in the student's history. Validated on real dynamic scenes.
- **Relevance**: very close to our planned safety layer and to the person-collision failure mode: an
  RGB-only filter for moving people, trained in a splat twin, with no online rendering.
- **Difference**: a separate filter on top of a nominal policy, not a memory-based navigator; not on a
  humanoid.

### 13.8 SafeHumanoidsPolicy

- **Paper**: Wang et al., *End-to-End Humanoid Robot Safe and Comfortable Locomotion Policy*, 2025.
  arXiv:2508.07611.
- **What it does**: maps lidar point clouds directly to G1 motor commands. Safety is a constraint in a
  constrained MDP: CBF ideas become costs optimised with P3O. Comfort rewards produce smooth sidesteps
  around people rather than abrupt stops. Tested on a real G1 with moving humans.
- **Relevance**: a G1 policy that avoids people on hardware, with safety as a constraint instead of a
  reward weight. That is an alternative to our collision penalty, which the policy trades off against
  progress.
- **Difference**: lidar, end-to-end to the joints, no splat training.

### 13.9 FOCUS: learned humanoid leg odometry

- **Paper**: Feng et al., *FOCUS: Foot Observation Confidence for Robust Humanoid Proprioceptive
  Odometry*, 2026. arXiv:2609.02222.
- **What it does**: predicts a continuous reliability weight per foot (trained in simulation without
  labels) and uses it to blend foot-kinematics velocity with the IMU in an EKF. It cuts real walking
  drift (ATE) by 70.8%.
- **Relevance**: a camera-free odometry source for the memory warp that runs on IMU and joint
  encoders only.
- **Difference**: state estimation only, no navigation.

### 13.10 ADAPT (FAST-LIO on the G1)

- **Paper**: Lyu et al., *ADAPT: Analytical Disturbance-Aware Policy Training for Humanoid
  Locomotion*, 2026. arXiv:2606.16542.
- **What it does**: adds an analytical disturbance observer to G1 locomotion policies. In its hardware
  setup, FAST-LIO runs on the G1's onboard computer at 100 Hz and supplies the body velocity and pose.
- **Relevance**: shows that the G1's own lidar odometry is accurate enough to stand in for the
  simulator's `base_lin_vel` and pose. That fills both of the first two gaps in 13.1.
- **Difference**: locomotion under external forces, not navigation.

### 13.11 Isaac Lab G1 sim-to-real guide (manual, not a paper)

- **Source**: Isaac Lab documentation, *Sim-to-Real Policy Transfer* (Newton backend, Unitree G1
  velocity tracking), 2026.
- **What it says**: policies that use `base_lin_vel` cannot be deployed. The guide trains a teacher
  with privileged inputs, distils a student that sees only the IMU, joint encoders and previous actions,
  then fine-tunes the student with RL, and exports to ONNX.
- **Relevance**: the ready-made path to a deployable walker that keeps our current interface, and the
  same recipe applies to the navigator's own velocity input.

### 13.12 Statistical reporting for RL

- **Paper**: Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice*,
  NeurIPS 2021. arXiv:2108.13264.
- **What it does**: shows that point estimates from a few runs mislead. It recommends the
  interquartile mean with stratified bootstrap 95% confidence intervals and performance profiles, and
  provides the `rliable` library.
- **Relevance**: our single-seed evals swing by about 8 points. The thesis tables (ablations, run
  comparisons) should report success with confidence intervals over several evaluation seeds and, where
  affordable, several training seeds.

### 13.13 ASENA: coding agents on a real G1, with a learned VLN tool

- **Paper**: Cheng et al. (NVIDIA), *ASENA: Self-evolving Agents for Embodied Navigation*, 2026.
  arXiv:2609.39207. Project page: https://asena-bot.github.io/.
- **What it does**:
  - A coding agent (Claude Code or Codex) writes, runs and repairs programs against a robot API
    (360° camera, Mid-360 lidar, odometry, IMU). It keeps notes and skills between tasks while the model
    weights stay fixed.
  - The optional ASENA-VLN tool is Qwen3-VL-4B with up to 8 monocular frames and a JSON instruction. It
    outputs 8 body-frame waypoints (x, y, θ) as binned tokens, with pixel-goal tokens as an auxiliary
    target. It is trained by imitation on MP3D/HM3D (4.3M samples, no RL).
  - On the G1, SONIC (Luo et al., Science Robotics 2026) does whole-body control. Lidar occupancy handles
    clearance. An independent safeguard caps speed at 0.12–0.35 m/s, expires commands after 2 s, and stops
    on stale odometry or a lost heartbeat.
  - The VLN model runs on a Jetson AGX Thor in 0.88 s with FP8 and a reduced vocabulary, so about 1 Hz.
- **Relevance**:
  - Confirms the deployment stack we assumed: a learned walker taking velocity commands, lidar SLAM odometry
    and an independent safety layer.
  - SONIC on the G1 replaces our walker's simulator-only `base_lin_vel` input.
  - It leaves out what our thesis targets: reactive 5 Hz avoidance of moving people, RL in a photoreal
    splat of the target site, and docking to a pose. At 1 Hz it is a route-level tool, not a local policy.
  - The coding agent with lidar tools beat the learned VLN policy, so a lidar planner is the baseline an
    examiner will ask about (section 11).

### 13.14 SGS: success-guided sampling of task configurations

- **Paper**: Zhang, Guaman Castro, Yin et al. (UW, NVIDIA), *A Balanced Data Diet: Addressing the
  Exploration Bottleneck in Mega-Scale RL for Robot Control*, CoRL 2026. arXiv:2610.12465. Project page:
  https://sgs-rl.github.io/.
- **What it does**:
  - Plain PPO with an outer loop that only changes which task configuration an environment resets to.
    A configuration is (start state, goal, environment). N of them are fixed before training
    (104k for locomotion, 32k for manipulation).
  - Each configuration keeps its last H = 100 outcomes, and their mean is its success rate p. The weight
    is a Beta-shaped kernel peaking at a target rate t: w = (p+ε)^{κt} (1−p+ε)^{κ(1−t)}. The next
    configuration is drawn from softmax(log w / T), with T = 2. Locomotion uses t = 0.66, κ = 5; manipulation
    t = 0.5, κ = 1. The floor ε keeps unsolved and mastered configurations in rotation.
  - With 4k to 1M parallel envs, it beats uniform sampling, a hand-made linear curriculum and PLR on
    ANYmal multi-terrain (73% vs 54% for PLR at 1M) and nut-and-bolt assembly (70% vs 6%). On easy
    insertion tasks it matches uniform sampling. Success was insensitive to most hyperparameters, but a
    denser configuration set helped (52k → 104k: 0.38 → 0.49).
  - Manipulation needed "Near-Goal" resets: removing them stopped learning. The policies are distilled to
    RGB and transfer zero-shot to a real UR5e.
- **Relevance**:
  - Our routes are drawn uniformly, and only global knobs adapt (dock tolerance, obstacle density). SGS
    is a per-route version of that, keyed on the same success signal. It fits the long tail we see:
    training success plateaus at 24–50%, and collisions with specific box layouts dominate failures.
  - The eval already replays a fixed bank of routes and box layouts per row (`eval_pairs`,
    `eval_obstacles`), so a training bank can reuse that code.
  - Our scale is about 1/20 of their smallest run (192 envs, roughly 90 finished episodes per iteration),
    so N and H must be much smaller (a few thousand routes, H ≈ 8–16).
  - The Near-Goal finding supports adding short spawns close to the goal for docking.

### 13.15 SIMPLE: simulation benchmark for humanoid loco-manipulation

- **Paper**: Wei, Ni, Liu, Zhao et al. (USC PSI Lab), *SIMPLE: Simulation-Based Policy Learning and
  Evaluation for Humanoid Loco-manipulation*, CoRL 2026. arXiv:2606.08278. Code:
  https://github.com/physical-superintelligence-lab/SIMPLE.
- **What it does**:
  - Physics runs in MuJoCo 3.3 and rendering in Isaac Sim 4.5 ("mujoco_isaac" dual simulation).
    Scenes are Habitat HSSD houses with Objaverse objects.
  - About 50 G1 whole-body tasks (pick, carry a box, open doors and ovens), with data from
    teleoperation or motion planning. VLAs (Psi-0, π0.5, GR00T N1.6, DreamZero) are evaluated
    client/server at three randomization levels (distractors, lighting, object pose).
  - SONIC runs as the unmodified C++ deploy process (`gear_sonic_deploy`) talking to the simulator
    over Unitree DDS, i.e. a sim-to-sim loop identical to the real robot's interface.
- **Relevance**:
  - No warehouse, stairs or terrain, and no RL. Not a training environment for us.
  - The useful part is the deploy-faithful SONIC loop: running our navigator against the real
    deploy binary in MuJoCo would check the velocity interface before hardware. Our Isaac Lab
    wrapper re-implements the planner and tracker calls in Python.
- **SONIC and stairs** (from the GR00T-WholeBodyControl release, not the SIMPLE paper):
  - The release training config drops clips whose names contain "stair" or "climb"
    (`gear_sonic/data_process/filter_and_copy_bones_data.py`).
  - The policy uses no height map, and the planner has no terrain input (its `height` input is
    pelvis height for squat and kneel).
  - The `trimesh` terrain only adds mild roughness. So the released SONIC is a flat-floor walker,
    and stairs need a separate perceptive walker.

### 13.16 Collision avoidance on a slow walker: filters, constraints, forecasting

Read for run 17. The diagnostic eval of `model_5048` (seed 11) showed that 70% of collisions involve
people or the AMR, most of them in the first 6 s of a route.

- **RoM-Nav** (Compton, Olkin, Bena, Ames; Caltech / Amazon. *Learning Safe Humanoid Navigation from
  Reduced Order Models*, arXiv:2609.19272):
  - An RL navigator on a G1 (3D LiDAR) is first trained on a reduced-order model, then fine-tuned
    with PPO plus imitation of that policy, with a frozen walker in the loop.
  - A Poisson safety filter turns raw occupancy (0.05 m grid, inflated by the robot radius) into a
    barrier function, and a closed-form CBF-QP projects the policy's planar velocity onto the safe set.
  - Out-of-distribution obstacles: without the filter 2 collisions, plus 4 on hanging tubes; with
    it none, and success never dropped (time to goal rose).
  - Relevance: the same layering as our hazard shield, a filter between navigator and walker built
    from occupancy. Ours reads the occupancy the hazard head predicts from RGB, not LiDAR, and is a
    simpler speed cap along the commanded direction, not a CBF-QP.
- **AsyncShield** (Yang et al., Alibaba Amap. arXiv:2604.24086):
  - An RL adapter between a slow cloud VLA and the robot. The intent issued in a past ego frame is
    re-mapped through a pose buffer, and the adapter trades intent tracking against LiDAR obstacle
    constraints, solved as a CMDP with PPO-Lagrangian. The collision radius is inflated for robustness.
  - Relevance: stale commands on a laggy executor are our SONIC situation (replanning up to 1 s,
    reference motion 13% slow). PPO-Lagrangian is the principled alternative to hand-tuning
    `COLLISION_WEIGHT`: a multiplier grows while the collision rate is above a budget.
- **RVN-Bench** (collision-aware visual navigation benchmark on Habitat 2.0 / HM3D,
  https://rvn-bench.github.io/):
  - PPO-Lagrangian and PPO reach nearly the same success (0.826 vs 0.824 in one split), with
    slightly fewer collisions for PPO-Lagrangian.
  - Relevance: constrained RL alone is not a large win. That is why run 17 changes the inputs (motion
    cues) and shaping (agent proximity) first, and keeps the Lagrangian as an option.
- **LOOP** (Mao, Liu, Yuan, Hu, Liu, Su; NTU. *Predict Before You Step*, arXiv:2609.25969):
  - A local avoidance policy for a Go2 between sparse waypoints and a frozen walker. A recurrent
    predictor forecasts occupancy 1 s ahead by warping the current LiDAR map with learned flow,
    from occupancy and ego-velocity histories.
  - 57.1% head-on success at 2.5–3.2 m/s obstacles, 8.2 points above a retrained reactive policy.
    The gain over a BEV policy without forecasting is smaller and scenario dependent.
  - Relevance: our BEV memory keeps only the latest position of a person, and the MLP sees one
    camera frame, so an approaching and a standing person look the same. Run 17 adds the cheapest
    form of history (3 camera feature frames). A forecasting hazard head (predict occupancy at
    t + 1 s) is the next step if that is not enough.
- **Layered Safety** (multistage CBF filters on the G1, arXiv:2603.00338): a predictive (MPC-like)
  CBF stage plus a real-time CBF-QP, both from a Poisson safety function of local occupancy, for
  dynamic obstacles. Heavier than we need now; cited for the predictive stage.
- **Constrained RL for legged robots** (arXiv:2309.15430) compares PPO-Lagrangian, IPO, CRPO and
  P3O on locomotion constraints; N-P3O matched PPO's performance with fewer violations.

### 13.17 SNAP: semantic and dynamic obstacles in one BEV (crowd nav without pedestrian states)

Read after evals of runs 17–19 (9 November 2026): learned policies plateau at ~71% success on
fixed warehouse routes; ~10% of episodes still end in a collision with a person, and shaping
(`agent_proximity`, `agent_speed`) did not move that number. The oracle controller (geodesic
only, no boxes or people) collides with a person on ~29% of the same routes, so the policy
already avoids most crowd contacts, but a structural share may remain. SNAP is the closest
published match to our actor design: one robot-centric map, no explicit `(position, velocity)`
vectors for people on the actor.

- **SNAP** (Wolfram, Roth, Yang, Cadena, Hutter; ETH / NVIDIA. *SNAP: Semantic Navigation Among
  Pedestrians*, arXiv:2611.03498, 2026; https://snap-navigation.github.io/):
  - **What it does**: PPO trains a local navigator on a legged robot (ANYmal-D) at 10 Hz with a
    frozen locomotion policy. The actor sees proprioception, the goal in the body frame, the last
    action, and a robot-centric **semantically annotated BEV** map (about 5 × 5 m, forward up).
    The map encodes **terrain risk classes** and **nearby dynamic obstacles in the same grid**, so
    the policy reasons jointly about where it may walk and how to react to pedestrians, **without**
    explicit pedestrian state on the actor. A CNN encodes the BEV; an MLP encodes proprioception;
    features are concatenated for a Gaussian velocity command in `[-1, 1]^3`. Training uses
    procedurally generated tiles with static obstacles, semantic patches (low- and high-risk terrain),
    and Social Force Model (SFM) pedestrians with randomized parameters, groups, and probability
    `p_react` of slowing for the robot. Rewards include dense progress toward the goal, an
    **exponential social proximity** term over people in the field of view, semantic terrain cost
    under the feet, collision failure, and smoothness regularizers (action rate, lateral velocity,
    momentum-filtered actions). Success requires staying within 0.5 m of the goal for 2 s, with
    brief departure allowed to evade pedestrians. The critic is asymmetric (binary traversability,
    occupancy with velocities). In simulation the method beats SARL, DRL-VO, and ViPlanner* on
    crowd and semantic benchmarks; real deployment uses a **pre-defined semantic map** (SLAM) and
    **LiDAR-detected pedestrians projected into the BEV**, not onboard RGB reconstruction.
  - **Relevance**:
    - Same hierarchical pattern as ours: high-level velocities, frozen low-level walking.
    - Same design goal as our thesis actor: **spatial crowd reasoning from a BEV, not per-agent
      tracking**. Their ablations show full **360°** BEV helps more than a 90° forward crop in
      dynamic scenes; our forward camera plus warped feature memory is a weaker version of that.
    - Their **social reward** is dense and exponential in distance, not a sparse collision penalty
      alone. Our `agent_proximity` / `agent_speed` terms are the same idea but much weaker (~−0.05
      per episode vs progress at ~+0.05 per step). SNAP suggests retuning or replacing proximity
      shaping before another constrained-RL or forecasting run.
    - Real ANYmal demos include **slowing and brief reversing** for oncoming pedestrians. Our SONIC
      stack clips forward speed to `[0, 0.4]` m/s with limited lateral speed; that matches our
      early-collision statistics (people spawned ≥3 m ahead on the route, often head-on, in the
      first ~6 s). SNAP does not solve that geometry by representation alone; they note that a
      5 × 5 m map limits reaction to **fast** pedestrians.
    - **What to take (implementation ideas)**:
      - Add **explicit occupancy / hazard channels** on the actor BEV (predicted from RGB+memory),
        not only an auxiliary hazard loss and a runtime shield. SNAP's actor **reads** the map;
        our hazard head mainly **trains** the memory encoder unless we concatenate predictions
        into `memory` observations.
      - **Forecasting** (see LOOP above): warp dynamic labels forward ~1 s into hazard targets,
        analogous to SNAP's instant raster plus time for head-on closure.
      - **Social reward in FOV or BEV mask**, SNAP-style `exp(-α distance)`, privileged in sim.
      - Optional **backup velocity** after SONIC smoke tests; optional **goal hold** that tolerates
        short evasion breaks (their success timer).
      - Pedestrian **density curriculum** separate from our SGS route curriculum.
    - **What not to copy or only adapt**:
      - **Semantic sidewalk / street classes** and `r_sem`: the Linden warehouse has racks and
        aisles, not urban terrain semantics; use geodesic progress and rack clearance instead.
      - **Deploy pipeline** (global semantic map + LiDAR paint-in): opposite of our RGB-only
        splat twin and deploy path; cite SNAP as related work with **more sensors at test time**.
      - **Euclidean progress** and procedural infinite worlds: we keep geodesic progress and the
        fixed 3DGS warehouse.
      - ViPlanner-style semantics unless we add zone labels to the splat.
  - **Difference from our warehouse line (runs 17–20)**:
    - **Observation**: we lift **DINO patch features** into a 4 × 4 m grid (`EgoFeatureMemory`);
      SNAP uses **hand-built semantic + occupancy channels**. We add a **hazard aux head** (16 × 16,
      0.25 m) and optional **HazardShield**; SNAP has no separate shield, only the learned policy.
    - **Scene**: single photorealistic Gaussian-splat warehouse with placed boxes and scripted
      people/AMR on routes, not SFM crowds on procedural sidewalks.
    - **Rate and robot**: 5 Hz G1 SONIC, 0.4 m/s cap; SNAP 10 Hz ANYmal with a wider command box
      (including reverse in hardware demos).
    - **Results (our eval, not theirs)**: ~71% success, ~23–28% collision, ~10% person share;
      shield in eval cuts rack hits but raises timeouts. Run 20 trained shield-on with a penalty per
      intervention; eval pending when this note was written. Oracle ~34% success / ~66% collision
      shows the benchmark is hard; SNAP's numbers are not directly comparable.
    - **Thesis positioning**: SNAP supports the claim that **BEV fusion of static layout and
      dynamics without ID tracking** is a strong crowd-navigation interface. Our contribution remains
      **RGB-only lifting into that BEV inside a 3DGS digital twin** and memory for occlusion, plus
      safety decoding (hazard head / shield), not ETH's map-plus-LiDAR deployment stack.

### 13.18 Where Run 21 still fails, and what else could be modelled or trained (November 2026)

Failure analysis of Run 21 (`model_8045`, 360 fixed routes, seeds 11–13, shield off): 71.7% success,
25% collision, 3.3% timeout, no falls.

- **Who is hit**: people 32 and the AMR 20 of 90 collisions (58% moving agents), boxes 22, racks 16.
- **Which body hits**: knees 49 and wrists 33 of 90. The feet and the torso almost never hit first. The
  route planner and box placement inflate obstacles by a 0.4 m disc, but the SONIC arm swing and
  knee lift reach beyond it.
- **When**: moving-agent hits are spread over 3–12 s; static hits mostly come after 12 s and in the
  middle of the route (median 5.6 m left to the goal; only 7% within 1.5 m), so docking at the goal is
  not the problem.
- **Route length**: 86% success under 4 m, 65% for 8–12 m, 76% above 12 m (long routes run mostly
  along open aisles).
- **No boxes ≠ easy**: the 42 routes without boxes still reach only 69%, because people and the AMR remain.

Options not yet in the pipeline, ordered by the evidence above:

1. **Whole-body clearance.** Use link-capsule distances (knees, wrists) to boxes and racks as a
   privileged critic input and a dense clearance reward instead of the root-disc distance; optionally
   add a per-link hazard target. This directly addresses 82 of 90 first contacts.
2. **Fault attribution for moving agents.** Log whether the robot was moving towards the agent or
   standing/backing when hit. Scripted agents walk head-on at up to 1.4 m/s against a 0.4 m/s robot,
   so some contacts are unavoidable. Reporting "robot-at-fault" collisions separates benchmark
   hardness from policy error (cf. the oracle's 29% person collisions).
3. **Reactive pedestrians.** Social Force Model agents that sidestep (H2INT, SNAP), instead of half
   yielding and half walking straight through. This is both more realistic and a curriculum axis
   (density, speed, reaction probability).
4. **Forecasting.** A hazard head that predicts occupancy 1 s ahead (LOOP), and feeding its
   predictions to the actor as BEV channels (SNAP), instead of only training the encoder with them.
5. **Wider awareness.** Agents arriving from the side are outside the forward camera and only enter
   the memory once seen. A side/rear camera or a wider FOV is the hardware answer; a longer memory
   decay is the cheap one.
6. **Non-terminal contacts.** Episodes end on the first contact, so the policy never learns to recover
   from a brush. A soft-contact phase (penalty, continue) matches deployment better.
7. **Chained-goal training.** The showcase chains goals without reset; training does not. Training
   with `chain_goal` episodes (and re-placed obstacles) exercises memory carry-over and long horizons.
8. **Visual realism of inserted obstacles.** Boxes are procedural textures; the policy may key on
   them. Randomizing textures from real photos, or rendering scanned USD assets, closes that gap and
   matters for transfer.
9. **Deployment gaps (13.1)**: command latency and walker response randomization, camera exposure and
   motion blur, odometry noise and drift in the memory warp, no `base_lin_vel`.
10. **Constrained RL** (PPO-Lagrangian with a collision budget, 13.16): a principled replacement for
    hand-tuned collision weights; expected gain is small (RVN-Bench).

---

## Reference list (alphabetical by first author)

1. Agarwal, A., et al. Legged Locomotion in Challenging Terrains using Egocentric Vision. 2022. arXiv:2211.07638.
2. Ames, A. D., et al. Control Barrier Functions: Theory and Applications. 2019. arXiv:1903.11199.
3. Anderson, P., et al. On Evaluation of Embodied Navigation Agents. 2018. arXiv:1807.06757.
4. Ben, Q., et al. Gallant: Voxel Grid-based Humanoid Locomotion and Local-navigation across 3D Constrained Terrains. 2025. arXiv:2511.14625.
5. Chaplot, D. S., et al. Learning to Explore using Active Neural SLAM. 2020. arXiv:2004.05155.
6. Chen, B.-H., et al. PRISM: Predictive Representation of Interaction Style and Motion for Social Robot Navigation. 2026. arXiv:2609.18125.
7. Chen, S., et al. Hand-Eye Autonomous Delivery: Learning Humanoid Navigation, Locomotion and Reaching. 2025. arXiv:2508.03068.
8. Chen, T., et al. Splat-Nav: Safe Real-Time Robot Navigation in Gaussian Splatting Maps. 2024. arXiv:2403.02751.
9. Cheng, X., et al. Extreme Parkour with Legged Robots. 2023. arXiv:2309.14341.
10. Compton, W. D., et al. Learning Safe Humanoid Navigation from Reduced Order Models. 2026. arXiv:2609.19272.
11. Cui, W., et al. Humanoid Occupancy: Enabling A Generalized Multimodal Occupancy Perception System on Humanoid Robots. 2025. arXiv:2507.20217.
12. Escontrela, A., et al. GaussGym: An open-source real-to-sim framework for learning locomotion from pixels. 2025. arXiv:2510.15352.
13. Finke, J., et al. Learning Vision-Based Omnidirectional Navigation: A Teacher-Student Approach Using Monocular Depth Estimation. 2026. arXiv:2603.01999.
14. Gong, Z., et al. Stairway to Success: An Online Floor-Aware Zero-Shot Object-Goal Navigation Framework via LLM-Driven Coarse-to-Fine Exploration. 2025. arXiv:2505.23019.
15. Gonzales, J., et al. LIMBO: Learning and Internalizing Model-Free Barrier Objectives for Agile and Safe Whole-Body Control. 2026. arXiv:2609.22075.
16. Han, H., et al. GuideWalk: Learning Unified Autonomous Navigation and Locomotion for Humanoid Robots across Versatile Terrains. 2026. arXiv:2606.10449.
17. Hoeller, D., et al. ANYmal Parkour: Learning Agile Navigation for Quadrupedal Robots. 2023. arXiv:2306.14874.
18. Hou, R., et al. RAVEN: Reinforcement-Adaptive Visibility-Graph Planning for Robust Humanoid Navigation with Collision-Free MPC. 2026. arXiv:2607.15701.
19. Hu, Y., et al. RAVEN: Long-Horizon Reasoning & Navigation with a Visuo-Spatio-Temporal Memory. 2026. arXiv:2606.25206.
20. Huang, W., et al. SONG: A Photorealistic 3D Gaussian Simulation Platform for Benchmarking Social Navigation. 2026. arXiv:2607.25219.
21. Jain, A., et al. TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations. 2026. arXiv:2609.30222.
22. Jiang, P., et al. Learning to Evolve: Multi-modal Interactive Fields for Robust Humanoid Navigation in Dynamic Environments. 2026. arXiv:2605.21935.
23. Jiang, Y., et al. Omnidirectional Humanoid Locomotion on Stairs via Unsafe Stepping Penalty and Sparse LiDAR Elevation Mapping. 2026. arXiv:2603.07928.
24. Kerbl, B., et al. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. 2023. arXiv:2308.04079.
25. Kumar, A., et al. RMA: Rapid Motor Adaptation for Legged Robots. 2021. arXiv:2107.04034.
26. Li, A., et al. TANGO: Humanoid Navigation in Cluttered Environments with a Whole-Body Vision-Language-Action Model. 2026. arXiv:2609.09158.
27. Li, P., et al. KiVi: Kinesthetic-Visuospatial Integration for Dynamic and Safe Egocentric Legged Locomotion. 2025. arXiv:2509.23650.
28. Li, P., et al. TAGA: Terrain-aware Active Gaze Learning for Generalizable Agile Humanoid Locomotion. 2026. arXiv:2606.05880.
29. Liu, J., et al. REAL: Robust Extreme Agility via Spatio-Temporal Policy Learning and Physics-Guided Filtering. 2026. arXiv:2603.17653.
30. Long, J., et al. Learning Humanoid Locomotion with Perceptive Internal Model. 2024. arXiv:2411.14386.
31. Luo, S., et al. Look Forward to Walk Backward: Efficient Terrain Memory for Backward Locomotion with Forward Vision. 2026. arXiv:2603.03138.
32. Luo, Y., et al. LP-NavOA: Integrated Local Navigation and Obstacle Avoidance for Humanoid Robots under Limited Perception. 2026. arXiv:2606.23249.
33. Ma, Y., et al. PASSAGE: Scaling Scene-Aligned Motion Learning for Perceptive Humanoid Traversal in Cluttered Environments. 2026. arXiv:2609.18732.
34. Niantic Spatial, Flexion, NVIDIA. Closing the Sim2Real Gap for Humanoids. Blog post, 20 July 2026. https://www.nianticspatial.com/blog/flexion-humanoid-real2sim-sim2real
35. NVIDIA. Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning. 2025. arXiv:2511.04831.
36. Oquab, M., et al. DINOv2: Learning Robust Visual Features without Supervision. 2023. arXiv:2304.07193.
37. Philion, J., Fidler, S. Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly Unprojecting to 3D. 2020. arXiv:2008.05711.
38. Pinto, L., et al. Asymmetric Actor Critic for Image-Based Robot Learning. 2017. arXiv:1710.06542.
39. Qu, G., et al. ResSafe: Learning Safety Filtering with Residual Reinforcement Learning for Humanoids. 2026. arXiv:2609.15988.
40. R., T., et al. SILICA: Repurposing Diffusion Priors for Joint Glass Segmentation and Depth Estimation. 2026. arXiv:2607.24249.
41. Ramakrishnan, S. K., Al-Halah, Z., Grauman, K. Occupancy Anticipation for Efficient Exploration and Navigation. 2020. arXiv:2008.09285.
42. Rudin, N., et al. Advanced Skills by Learning Locomotion and Local Navigation End-to-End. 2022. arXiv:2209.12827.
43. Rudin, N., et al. Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning. 2021. arXiv:2109.11978.
44. Schulman, J., et al. Proximal Policy Optimization Algorithms. 2017. arXiv:1707.06347.
45. Schwarke, C., et al. RSL-RL: A Learning Library for Robotics Research. 2025. arXiv:2509.10771.
46. Shah, D., et al. ViNT: A Foundation Model for Visual Navigation. 2023. arXiv:2306.14846.
47. Shen, A., et al. Human-Human & Human-Robot Interaction Transformer (H2INT) for Robot Navigation in Dense and Uncertain Crowds. 2026. arXiv:2609.05300.
48. Shi, H., et al. OneOcc: Semantic Occupancy Prediction for Legged Robots with a Single Panoramic Camera. 2025. arXiv:2511.03571.
49. Shi, J., et al. Optimal-Horizon Social Robot Navigation in Heterogeneous Crowds. 2026. arXiv:2603.00507.
50. Siméoni, O., et al. DINOv3. 2025. arXiv:2508.10104.
51. Soualhi, T., et al. Towards Socially Compliant Navigation in Deep Reinforcement Learning via Proxemics-Based Reward Modeling. 2026. arXiv:2608.12917.
52. Sridhar, A., et al. NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration. 2023. arXiv:2310.07896.
53. Tobin, J., et al. Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. 2017. arXiv:1703.06907.
54. Wang, H., et al. BeamDojo: Learning Agile Humanoid Locomotion on Sparse Footholds. 2025. arXiv:2502.10363.
55. Wang, W., et al. Learning Humanoid Navigation from Human Data. 2026. arXiv:2604.00416.
56. Wijmans, E., et al. DD-PPO: Learning Near-Perfect PointGoal Navigators from 2.5 Billion Frames. 2019. arXiv:1911.00357.
57. Wu, Y., et al. EmbodiedOcc: Embodied 3D Occupancy Prediction for Vision-based Online Scene Understanding. 2024. arXiv:2412.04380.
58. Xia, Z., et al. Habitat-GS: A High-Fidelity Navigation Simulator with Dynamic Gaussian Splatting. 2026. arXiv:2604.12626.
59. Xue, H., et al. Collision-Free Humanoid Traversal in Cluttered Indoor Scenes. 2026. arXiv:2601.16035.
60. Yang, L., et al. CBF-RL: Safety Filtering Reinforcement Learning in Training with Control Barrier Functions. 2025. arXiv:2510.14959.
61. Yang, L., et al. PAC-MAN: Perception-Aware CBF-RL for Whole-Body Safety in Humanoid Dodgeball. 2026. arXiv:2607.28623.
62. Yang, R., et al. Neural Volumetric Memory for Visual Locomotion Control. 2023. arXiv:2304.01201.
63. Ye, J., et al. Auxiliary Tasks Speed Up Learning PointGoal Navigation. 2020. arXiv:2007.04561.
64. Ye, V., et al. gsplat: An Open-Source Library for Gaussian Splatting. 2024. arXiv:2409.06765.
65. Yoo, S., et al. ReaDy-Go: Real-to-Sim Dynamic 3D Gaussian Splatting Simulation for Environment-Specific Visual Navigation with Moving Obstacles. 2026. arXiv:2602.11575.
66. Zhu, S., et al. VR-Robo: A Real-to-Sim-to-Real Framework for Visual Robot Navigation and Locomotion. 2025. arXiv:2502.01536.
67. Zhuang, Z., et al. Humanoid Parkour Learning. 2024. arXiv:2406.10759.

Added in section 13 (October 2026):

68. Agarwal, R., et al. Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021. arXiv:2108.13264.
69. Chhablani, G., et al. EmbodiedSplat: Personalized Real-to-Sim-to-Real Navigation with Gaussian Splats from a Mobile Device. 2025. arXiv:2509.17430.
70. Feng, K., et al. FOCUS: Foot Observation Confidence for Robust Humanoid Proprioceptive Odometry. 2026. arXiv:2609.02222.
71. Kim, H., et al. LEGS: Fine-Tuning Teleop-Free VLAs for Humanoid Loco-manipulation in an Embodied Gaussian Splatting World. 2026. arXiv:2606.01458.
72. Liu, J., et al. NavGSim: High-Fidelity Gaussian Splatting Simulator for Large-Scale Navigation. 2026. arXiv:2603.15186.
73. Lyu, B., et al. ADAPT: Analytical Disturbance-Aware Policy Training for Humanoid Locomotion. 2026. arXiv:2606.16542.
74. Mu, T., et al. When Should We Prefer State-to-Visual DAgger Over Visual Reinforcement Learning? 2024. arXiv:2412.13662.
75. Wang, Z., et al. End-to-End Humanoid Robot Safe and Comfortable Locomotion Policy. 2025. arXiv:2508.07611.
76. Yoo, S., et al. Distilling Privileged Control Barrier Functions into RGB-Only Safety Filters for Dynamic Visual Navigation. 2026. arXiv:2609.36520.
77. Zhang, Q., et al. Distillation-PPO: A Novel Two-Stage Reinforcement Learning Framework for Humanoid Robot Perceptive Locomotion. 2025. arXiv:2503.08299.
78. Cheng, A.-C., et al. ASENA: Self-evolving Agents for Embodied Navigation. 2026. arXiv:2609.39207.
79. Luo, Z., et al. SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control. Science Robotics 11(117), eaed4592, 2026.
80. Zhang, O., Guaman Castro, M., Yin, P., et al. A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control. CoRL 2026. arXiv:2610.12465.
81. Wei, S., Ni, Z., Liu, J., Zhao, Z., et al. SIMPLE: Simulation-Based Policy Learning and Evaluation for Humanoid Loco-manipulation. CoRL 2026. arXiv:2606.08278.
82. Compton, W. D., Olkin, Z., Bena, R., Ames, A. D. Learning Safe Humanoid Navigation from Reduced Order Models. arXiv:2609.19272, 2026.
83. Yang, K., Chu, Z., Guo, Y., et al. AsyncShield: A Plug-and-Play Edge Adapter for Asynchronous Cloud-based VLA Navigation. arXiv:2604.24086, 2026.
84. RVN-Bench: A Benchmark for Reactive Visual Navigation. https://rvn-bench.github.io/, 2026.
85. Mao, Y., Liu, F., Yuan, S., Hu, T., Liu, R., Su, R. Predict Before You Step: Auditable Occupancy Forecasting for Dynamic Obstacle Avoidance under Sparse Guidance. arXiv:2609.25969, 2026.
86. Layered Safety: Enhancing Autonomous Collision Avoidance via Multistage CBF Safety Filters. arXiv:2603.00338, 2026.
87. Evaluation of Constrained Reinforcement Learning Algorithms for Legged Locomotion. arXiv:2309.15430, 2023.
88. Wolfram, J., Roth, P., Yang, F., Cadena, C., Hutter, M. SNAP: Semantic Navigation Among Pedestrians. arXiv:2611.03498, 2026. https://snap-navigation.github.io/
