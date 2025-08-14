import pybullet as p
import pybullet_data
import time
import numpy as np
np.set_printoptions(suppress=True)


class PegInsertionEnvironment:
    def __init__(self, gui=True, hz=60, initial_position=[0.40, 0.00], force_consistent_rendering=True):
        self.hz = hz
        self.gui = gui
        self.initial_position = initial_position
        self.force_consistent_rendering = force_consistent_rendering

        # Connect to simulation with rendering setup based on user preference
        if gui:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
        
        # Store connection info for debugging
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # Load ground and table
        self.plane_id = p.loadURDF("plane.urdf")
        self.table_id = p.loadURDF("table/table.urdf", [0.5, 0, 0])
        self.table_height = 0.62

        # Load Franka Panda
        start_pos = [0, 0, self.table_height]
        start_ori = p.getQuaternionFromEuler([0, 0, 0])
        self.franka_id = p.loadURDF("franka_panda/panda.urdf", start_pos, start_ori, useFixedBase=True)

        # Joint indices for the 7 DOF arm (not including fingers)
        self.joint_indices = [0, 1, 2, 3, 4, 5, 6]
        self.gripper_indices = [9, 10]  # Finger joint indices for Franka Panda
        self.eef_index = 11  # End effector link index

        # Default initial joint positions
        initial_joint_positions = [0, -0.4, 0, -2.4, 0, 2.0, 0.8]

        # Move to initial joint positions
        for i, pos in zip(self.joint_indices, initial_joint_positions):
            p.resetJointState(self.franka_id, i, pos)

        # Open the gripper
        gripper_open_positions = [0.04, 0.04]
        for i, pos in zip(self.gripper_indices, gripper_open_positions):
            p.resetJointState(self.franka_id, i, pos)

        # Get current EEF pose
        eef_state = p.getLinkState(self.franka_id, self.eef_index)
        self.eef_pos = np.array(eef_state[4])  # position
        self.eef_ori = eef_state[5]            # orientation (quaternion)

        # Create and attach peg
        self._create_and_attach_peg()

        # Create insertion hole on table
        self._create_insertion_hole()

        # Close the gripper to hold the peg
        self._close_gripper()

        print("Peg insertion environment initialized successfully!")

    def _create_and_attach_peg(self):
        """Create the peg and attach it to the end effector."""
        # Peg dimensions (rectangular prism)
        self.peg_width = 0.024   # 2.4cm width (x-axis)
        self.peg_depth = 0.024   # 1.2cm depth (y-axis)
        self.peg_height = 0.08   # 8cm height (z-axis)

        # Create peg collision and visual shapes
        peg_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[self.peg_width/2, self.peg_depth/2, self.peg_height/2]
        )
        peg_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[self.peg_width/2, self.peg_depth/2, self.peg_height/2],
            rgbaColor=[0, 1, 0, 1]  # Green peg
        )

        # Calculate proper peg position
        peg_start_pos = [self.eef_pos[0], self.eef_pos[1], self.eef_pos[2] - self.peg_height / 2 + 0.02]

        # Create peg body
        self.peg_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=peg_collision,
            baseVisualShapeIndex=peg_visual,
            basePosition=peg_start_pos,
            baseOrientation=self.eef_ori
        )

        # Create constraint to attach peg to end effector
        self.peg_joint = p.createConstraint(
            parentBodyUniqueId=self.franka_id,
            parentLinkIndex=self.eef_index,
            childBodyUniqueId=self.peg_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, self.peg_height/2 - 0.02],
            childFramePosition=[0, 0, 0],
            parentFrameOrientation=[0, 0, 0, 1],
            childFrameOrientation=[0, 0, 0, 1]
        )

        # Configure constraint for maximum rigidity
        p.changeConstraint(self.peg_joint, maxForce=50000)

        print(f"Rectangular peg properly attached as fixed joint at position: {peg_start_pos}")

    def _create_insertion_hole(self):
        """Create a hollow box (hole) on the table for peg insertion."""
        # Hole dimensions - slightly larger than peg
        clearance = 0.002  # 2mm clearance on each side
        hole_width = self.peg_width + 2 * clearance   # Slightly wider than peg
        hole_depth = self.peg_depth + 2 * clearance   # Slightly deeper than peg
        hole_height = 0.05  # 5cm deep hole
        wall_thickness = 0.02  # 2cm thick walls

        # Position the hole on the table (you can adjust this position)
        hole_pos = [self.initial_position[0], self.initial_position[1], self.table_height + hole_height/2]

        # Create the outer box (walls)
        outer_width = hole_width + 2 * wall_thickness
        outer_depth = hole_depth + 2 * wall_thickness
        
        outer_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[outer_width/2, outer_depth/2, hole_height/2]
        )
        outer_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[outer_width/2, outer_depth/2, hole_height/2],
            rgbaColor=[0.8, 0.8, 0.8, 1.0]  # Light gray
        )

        # Create the inner box (hole - this will be removed via compound shape)
        inner_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[hole_width/2, hole_depth/2, hole_height/2 + 0.001]  # Slightly taller to ensure clean cut
        )

        # Create compound shape: outer box minus inner box
        # We'll create 4 walls instead of using compound shapes for better physics
        wall_positions = [
            # Front wall
            [hole_pos[0] + (hole_width/2 + wall_thickness/2), hole_pos[1], hole_pos[2]],
            # Back wall  
            [hole_pos[0] - (hole_width/2 + wall_thickness/2), hole_pos[1], hole_pos[2]],
            # Left wall
            [hole_pos[0], hole_pos[1] + (hole_depth/2 + wall_thickness/2), hole_pos[2]],
            # Right wall
            [hole_pos[0], hole_pos[1] - (hole_depth/2 + wall_thickness/2), hole_pos[2]]
        ]
        
        wall_shapes = [
            # Front and back walls (thin in x, full in y)
            [wall_thickness/2, outer_depth/2, hole_height/2],
            [wall_thickness/2, outer_depth/2, hole_height/2],
            # Left and right walls (full in x, thin in y) 
            [hole_width/2, wall_thickness/2, hole_height/2],
            [hole_width/2, wall_thickness/2, hole_height/2]
        ]

        self.hole_walls = []
        for i, (pos, shape) in enumerate(zip(wall_positions, wall_shapes)):
            wall_collision = p.createCollisionShape(
                shapeType=p.GEOM_BOX,
                halfExtents=shape
            )
            wall_visual = p.createVisualShape(
                shapeType=p.GEOM_BOX,
                halfExtents=shape,
                rgbaColor=[1.0, 0.0, 0.0, 1.0]  # Red color
            )
            
            wall_id = p.createMultiBody(
                baseMass=0,  # Static walls
                baseCollisionShapeIndex=wall_collision,
                baseVisualShapeIndex=wall_visual,
                basePosition=pos
            )
            self.hole_walls.append(wall_id)

        # Store hole information for reference
        self.hole_position = hole_pos
        self.hole_width = hole_width
        self.hole_depth = hole_depth
        self.hole_height = hole_height

    def _close_gripper(self):
        """Close the gripper to hold the peg."""
        gripper_closed_positions = [0.01, 0.01]
        for i, pos in zip(self.gripper_indices, gripper_closed_positions):
            p.setJointMotorControl2(
                self.franka_id,
                i,
                p.POSITION_CONTROL,
                pos,
                force=10,
                positionGain=0.3,
                velocityGain=1.0
            )

        # Let the gripper settle
        for _ in range(10):
            p.stepSimulation()
            if self.gui:
                time.sleep(1/self.hz)

    def move_smooth(self, target, duration=3.0, relative=True, stop_on_contact=False, contact_threshold=0.5):
        current_eef_state = p.getLinkState(self.franka_id, self.eef_index)
        start_pos = np.array(current_eef_state[4])
        
        if relative:
            target_pos = start_pos + np.array(target)
        else:
            target_pos = np.array(target)

        total_steps = int(duration * self.hz)        
        for step in range(total_steps):
            if stop_on_contact:
                total_force = 0
                
                contact_points = p.getContactPoints(bodyA=self.peg_id, bodyB=self.table_id)
                for contact in contact_points:
                    normal_force = contact[9]  # Normal force magnitude
                    total_force += abs(normal_force)
                
                for wall_id in self.hole_walls:
                    wall_contacts = p.getContactPoints(bodyA=self.peg_id, bodyB=wall_id)
                    for contact in wall_contacts:
                        normal_force = contact[9]  # Normal force magnitude
                        total_force += abs(normal_force)
                
                if total_force > contact_threshold:
                    print(f"Contact detected! Total force: {total_force:.2f}N - Stopping movement")
                    break
            
            t = step / (total_steps - 1) if total_steps > 1 else 1.0
            
            alpha = 3 * t**2 - 2 * t**3
            
            current_target = start_pos + alpha * (target_pos - start_pos)
            
            joint_positions = p.calculateInverseKinematics(
                self.franka_id, 
                self.eef_index, 
                current_target, 
                self.eef_ori,
                maxNumIterations=100,
                residualThreshold=1e-5
            )

            for j, joint_pos in zip(self.joint_indices, joint_positions):
                p.setJointMotorControl2(
                    self.franka_id, 
                    j, 
                    p.POSITION_CONTROL, 
                    joint_pos, 
                    force=200,
                    positionGain=0.1,
                    velocityGain=1.0
                )

            # Step simulation
            p.stepSimulation()
            if self.gui:
                time.sleep(1/self.hz)

        # Update stored end effector position after movement
        final_eef_state = p.getLinkState(self.franka_id, self.eef_index)
        self.eef_pos = np.array(final_eef_state[4])
        self.eef_ori = final_eef_state[5]

    def get_current_position(self):
        p.stepSimulation()
        eef_state = p.getLinkState(self.franka_id, self.eef_index)
        current_pos = np.array(eef_state[4])
        current_ori = eef_state[5]
        
        self.eef_pos = current_pos
        self.eef_ori = current_ori
        
        return current_pos

    def render_views(self, save_images=True, side_path="data/peg_insertion_test/side_view.png", wrist_path="data/peg_insertion_test/wrist_view.png"):
        # Ensure simulation is synchronized and OpenGL state is consistent
        p.stepSimulation()
        
        # Get current end effector state for wrist camera
        eef_state = p.getLinkState(self.franka_id, self.eef_index)
        eef_pos = np.array(eef_state[4])
        eef_ori = eef_state[5]  # quaternion
        
        # Convert quaternion to rotation matrix for camera orientation
        eef_rot_matrix = p.getMatrixFromQuaternion(eef_ori)
        eef_rot_matrix = np.array(eef_rot_matrix).reshape(3, 3)
        
        # Wrist camera setup (looking down from end effector, rotated 90 degrees)
        wrist_cam_pos = eef_pos + np.array([-0.1, 0., 0.1])  # 10cm above end effector
        wrist_target = eef_pos + np.array([0, 0, -0.1])   # Looking down
        wrist_up = [1, 0, 0]  # Rotated 90 degrees from [0, 1, 0] to [1, 0, 0]
        
        # Diagonal side camera setup
        side_cam_pos = np.array([0.5, 0.1, self.table_height + 0.2])  # Positioned diagonally
        side_target = np.array([0.4, 0.0, self.table_height])  # Looking at hole position
        side_up = [0, 0, 1]  # Up direction
        
        # Use same simple camera parameters as cube environment
        width, height = 512, 512  
        fov = 60  # Standard FOV like cube environment
        aspect = width / height
        near = 0.01
        far = 10.0
        
        # Compute view and projection matrices for wrist camera
        wrist_view_matrix = p.computeViewMatrix(
            cameraEyePosition=wrist_cam_pos,
            cameraTargetPosition=wrist_target,
            cameraUpVector=wrist_up
        )
        
        # Compute view and projection matrices for side camera
        side_view_matrix = p.computeViewMatrix(
            cameraEyePosition=side_cam_pos,
            cameraTargetPosition=side_target,
            cameraUpVector=side_up
        )
        
        # Projection matrix (same for both cameras)
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=fov,
            aspect=aspect,
            nearVal=near,
            farVal=far
        )
        
        # Use simple rendering like cube environment (no special renderer or flags)
        wrist_img = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=wrist_view_matrix,
            projectionMatrix=projection_matrix
            # No renderer or flags - use defaults like cube environment
        )
        
        # Render side camera view with simple rendering
        side_img = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=side_view_matrix,
            projectionMatrix=projection_matrix
            # No renderer or flags - use defaults like cube environment
        )
        
        # Extract RGB data like cube environment (keep RGBA format)
        wrist_rgb = np.array(wrist_img[2], dtype=np.uint8).reshape(height, width, 4)[:,:,:3]
        side_rgb = np.array(side_img[2], dtype=np.uint8).reshape(height, width, 4)[:,:,:3]

        # Save images directly like cube environment (no post-processing)
        if save_images:
            
            # Save directly with PIL like cube environment
            from PIL import Image
            Image.fromarray(wrist_rgb).save(wrist_path)
            Image.fromarray(side_rgb).save(side_path)

        return wrist_rgb, side_rgb

    def reset(self):
        """Reset the environment to initial state."""
        # Reset robot to initial joint positions
        initial_joint_positions = [0, -0.4, 0, -2.4, 0, 2.0, 0.8]
        
        # First, reset joint states
        for i, pos in zip(self.joint_indices, initial_joint_positions):
            p.resetJointState(self.franka_id, i, pos)

        # Reset gripper to open position
        gripper_open_positions = [0.04, 0.04]
        for i, pos in zip(self.gripper_indices, gripper_open_positions):
            p.resetJointState(self.franka_id, i, pos)


        # Apply joint motor control to maintain reset positions
        for j, joint_pos in zip(self.joint_indices, initial_joint_positions):
            p.setJointMotorControl2(
                self.franka_id, 
                j, 
                p.POSITION_CONTROL, 
                joint_pos, 
                force=200,
                positionGain=0.3,
                velocityGain=1.0
            )
        
        # Apply gripper motor control
        for i, pos in zip(self.gripper_indices, gripper_open_positions):
            p.setJointMotorControl2(
                self.franka_id,
                i,
                p.POSITION_CONTROL,
                pos,
                force=10,
                positionGain=0.3,
                velocityGain=1.0
            )
        # Apply motor control to ensure robot actually moves to reset positions
        for _ in range(1):  # Give more time for the robot to settle
            p.stepSimulation()
            if self.gui:
                time.sleep(1/self.hz)

        # Update current EEF pose after robot has actually moved
        eef_state = p.getLinkState(self.franka_id, self.eef_index)
        self.eef_pos = np.array(eef_state[4])  # position
        self.eef_ori = eef_state[5]            # orientation (quaternion)

        # Reset peg position to be attached to end effector
        if hasattr(self, 'peg_id'):
            peg_start_pos = [self.eef_pos[0], self.eef_pos[1], self.eef_pos[2] - self.peg_height / 2 + 0.02]
            p.resetBasePositionAndOrientation(self.peg_id, peg_start_pos, self.eef_ori)

        # Close the gripper to hold the peg
        self._close_gripper()

        # Let the simulation settle more
        for _ in range(50):
            p.stepSimulation()
            if self.gui:
                time.sleep(1/self.hz)

        self.move_smooth(target=np.array([self.initial_position[0], self.initial_position[1], 0.7270]), duration=3.0, relative=False)

        # Final position update to ensure accuracy
        final_eef_state = p.getLinkState(self.franka_id, self.eef_index)
        self.eef_pos = np.array(final_eef_state[4])
        self.eef_ori = final_eef_state[5]

        print("Environment reset to initial state")
        return self.eef_pos

    def disconnect(self):
        """Disconnect from the simulation."""
        p.disconnect()
    
    def close(self):
        """Close the environment (alias for disconnect)."""
        self.disconnect()

    def apply_action(self, offset, initial_env=False, duration=3.0, insertion=False):
        if insertion:
            self.move_smooth(
                target=np.array([0.0, 0.0, -0.08]), 
                duration=3.0, 
                relative=True, 
                stop_on_contact=True, 
                contact_threshold=1.0
            )
            return
        if initial_env:
            self.move_smooth(target=np.array([0.0, 0.0, 0.04]), duration=duration, relative=True)
        else:
            self.move_smooth(target=np.array([offset[0], offset[1], offset[2]]), duration=1.0, relative=True)

# Live Visual Servoing Demo for Peg Insertion
if __name__ == "__main__":
    import torch
    import sys
    import os
    sys.path.append('.')
    from src.models import VisualServoingPolicy
    from src.data import VisualServoingDataset
    import torchvision.transforms as transforms
    from PIL import Image
    
    # Load the trained model
    model_path = "checkpoints/best_model.pth"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first or provide the correct path")
        exit(1)
    
    print("Loading trained model...")
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Create model (same config as training)
    model = VisualServoingPolicy(
        dinov2_model="facebook/dinov2-base",
        mlp_hidden_dims=[512, 256],
        dropout=0.1
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load normalization statistics from a dataset (to denormalize predictions)
    # Check if we have peg insertion data
    if os.path.exists('./processed_data/train_labels.csv'):
        labels_file = './processed_data/train_labels.csv'
        data_dir = '.'
    elif os.path.exists('./data/peg_insertion_1000.csv'):
        labels_file = './data/peg_insertion_1000.csv'  
        data_dir = '.'
    else:
        print("No training data found. Please ensure you have either:")
        print("- ./processed_data/train_labels.csv")
        print("- ./data/peg_insertion_1000.csv")
        exit(1)
    
    dataset = VisualServoingDataset(
        data_dir=data_dir,
        labels_file=labels_file,
        augment=False
    )
    
    # Debug: Print normalization stats
    print(f"Action mean: {dataset.action_mean}")
    print(f"Action std: {dataset.action_std}")
    
    # Set up image preprocessing (same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    print("Starting live visual servoing demo for peg insertion...")
    print("Controls:")
    print("  - SPACE: Take action with current prediction")
    print("  - R: Reset robot to initial position")
    print("  - S: Save current wrist view")
    print("  - I: Attempt insertion (move down)")
    print("  - Q: Quit")
    
    # Create environment
    env = PegInsertionEnvironment(gui=True, hz=60)
    env.reset()
    misalignment = np.array([2.0, 1.0])
    env.apply_action(offset=np.array([misalignment[0]/100., misalignment[1]/100., 0.0]))

    
    step_count = 0
    max_steps = 20
    
    # Get hole position for distance calculation
    hole_pos = env.hole_position[:2]  # x, y only
    
    print(f"Hole position: [{hole_pos[0]:.3f}, {hole_pos[1]:.3f}]")
    print(f"Initial robot position: {env.get_current_position()}")

    while True:
        # Render current wrist view
        temp_wrist_path = "temp_wrist_view.png"
        wrist_rgb, side_rgb = env.render_views(
            save_images=True,
            wrist_path=temp_wrist_path,
            side_path="temp_peg_side_view.png"
        )
        
        # Load and preprocess wrist image
        image = Image.open(temp_wrist_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0)  # Add batch dimension
        
        # Get model prediction
        with torch.no_grad():
            predicted_action = model(input_tensor)
            # Debug: Print raw model output
            print(f"Raw model output: {predicted_action[0].numpy()}")
            # Denormalize the action
            denormalized_action = dataset.denormalize_action(predicted_action)
            delta_x, delta_y = denormalized_action[0].numpy()
            print(f"After denormalization: [{delta_x:.6f}, {delta_y:.6f}]")
        
        # Get current position
        current_pos = env.get_current_position()
        current_offset = current_pos[:2] - hole_pos  # x, y only
        # Calculate distance to hole
        distance_to_hole = np.linalg.norm(current_offset)
        
        # Display current state
        print(f"\n--- Step {step_count + 1}/{max_steps} ---")
        print(f"Current XY position: [{current_pos[0]:.3f}, {current_pos[1]:.3f}]")
        print(f"Hole XY position: [{hole_pos[0]:.3f}, {hole_pos[1]:.3f}]")
        print(f"Distance to hole: {distance_to_hole:.3f}")
        print(f"Model prediction: Δx={delta_x:.3f}, Δy={delta_y:.3f}")
        # Check if aligned for insertion
        if distance_to_hole < 0.01:  # 1cm tolerance
            print("🎯 ALIGNED FOR INSERTION! Use 'I' to insert peg")
        
        # Check if max steps reached
        if step_count >= max_steps:
            print("⏰ Max steps reached. Use 'R' to reset.")
        
        # Wait for user input
        action = input("Action [SPACE=step, R=reset, S=save, I=insert, Q=quit]: ").strip().lower()
        
        if action == 'q':
            break
        elif action == 'r':
            env.reset()
            misalignment = np.round(np.random.uniform(-3, 3, size=2), 2)
            env.apply_action(offset=np.array([misalignment[0]/100., misalignment[1]/100., 0.0]))
            step_count = 0
            print("Reset to random misalignment position!")
            continue
        elif action == 's':
            save_path = f"peg_demo_step_{step_count:03d}.png"
            wrist_rgb, side_rgb = env.render_views(
                save_images=True,
                wrist_path=save_path,
                side_path=f"peg_demo_side_{step_count:03d}.png"
            )
            print(f"Saved views to {save_path}")
            continue
        elif action == 'i':
            print("Attempting insertion...")
            env.apply_action(offset=np.array([0.0, 0.0, 0.0]), insertion=True)
            print("Insertion attempt completed!")
            continue
        elif action == '' or action == ' ':  # SPACE or Enter
            # Apply predicted action (only x, y movement - no z)
            env.apply_action(offset=np.array([delta_x/100., delta_y/100., 0.0]))
            step_count += 1
        else:
            print("Invalid input. Use SPACE, R, S, I, or Q")
    
    env.close()
    print("Peg insertion demo finished!")
