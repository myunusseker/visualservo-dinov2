import time
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image


class CubeEnvironment:
    """Simple environment where a cube is pushed towards a goal."""

    def __init__(self, gui: bool = True, speed: int = 60, goal_position: list = [0.5, 0.5, 0]):
        self.speed = speed
        self.gui = gui
        self.goal_position = np.array(goal_position)
        if self.gui:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

        self.plane_id = p.loadURDF("plane.urdf")
        self.block_id = None

        self.last_camera_target = None
        self.last_camera_distance = 0.7 #0.7
        self.last_camera_yaw = -45
        self.last_camera_pitch = -45

    def reset(self, start_pos = [0, 0, 0.02]) -> np.ndarray:
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        self.plane_id = p.loadURDF("plane.urdf")

        start_pos = start_pos
        start_orientation = p.getQuaternionFromEuler([0, 0, 0])
        self.block_id = p.loadURDF("cube_small.urdf", start_pos, start_orientation)
        p.changeVisualShape(self.block_id, -1, rgbaColor=[0, 0, 1, 1])

        goal_visual = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=0.1,
            length=0.001,
            rgbaColor=[1, 0, 0, 0.6],
            visualFramePosition=[0, 0, 0],
        )

        self.goal_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=goal_visual,
            basePosition=self.goal_position,
        )

        return self.get_state()

    def get_state(self) -> np.ndarray:
        pos, _ = p.getBasePositionAndOrientation(self.block_id)
        return np.array(pos)

    def apply_action(self, force_vector):
        p.applyExternalForce(
            objectUniqueId=self.block_id,
            linkIndex=-1,
            forceObj=force_vector,
            posObj=[0, 0, 0],
            flags=p.WORLD_FRAME,
        )

        for _ in range(240):
            pos, _ = p.getBasePositionAndOrientation(self.block_id)
            self.last_camera_target = pos
            p.resetDebugVisualizerCamera(
                cameraDistance=self.last_camera_distance,
                cameraYaw=self.last_camera_yaw,
                cameraPitch=self.last_camera_pitch,
                cameraTargetPosition=pos,
            )
            p.stepSimulation()

            if self.gui:
                time.sleep(1 / self.speed)

        return self.get_state()
    
    def safe_image_from_pybullet(self, raw_img, width, height):
        """Converts raw PyBullet RGB image to a valid Image object."""
        if not isinstance(raw_img, np.ndarray):
            raw_img = np.array(raw_img, dtype=np.uint8)

        img = raw_img.reshape((height, width, 4))  # PyBullet always returns RGBA

        try:
            return Image.fromarray(img)  # Let PIL auto-detect RGBA
        except ValueError:
            # Fallback: explicitly set mode
            return Image.fromarray(img, mode="RGBA")

    def render_views(self, topdown_path="topdown.png", side_path="side.png", use_static_side=True):
        # Get block position for tracker view
        block_pos, _ = p.getBasePositionAndOrientation(self.block_id)

        # ---- Top-down camera ----
        view_matrix_top = p.computeViewMatrix(
            cameraEyePosition=[0.5, 0.5, 1],
            cameraTargetPosition=[0.5, 0.5, 0],
            cameraUpVector=[0, 1, 0]
        )

        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=1.0, nearVal=0.1, farVal=3.1
        )

        _, _, rgb_top, _, _ = p.getCameraImage(
            width=512,
            height=512,
            viewMatrix=view_matrix_top,
            projectionMatrix=proj_matrix
        )

        # ---- Side camera ----
        if use_static_side:
            # Static side view from initial position
            view_matrix_side = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=[0.2, 0.2, 0],  # Always look at center
                distance=self.last_camera_distance,
                yaw=self.last_camera_yaw,
                pitch=self.last_camera_pitch,
                roll=0,
                upAxisIndex=2
            )
        else:
            # Tracker camera (match GUI debug camera) - follows the cube
            if self.last_camera_target is None:
                self.last_camera_target = block_pos

            view_matrix_side = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=self.last_camera_target,
                distance=self.last_camera_distance,
                yaw=self.last_camera_yaw,
                pitch=self.last_camera_pitch,
                roll=0,
                upAxisIndex=2
            )

        _, _, rgb_side, _, _ = p.getCameraImage(
            width=512,
            height=512,
            viewMatrix=view_matrix_side,
            projectionMatrix=proj_matrix,
        )

        img_top = self.safe_image_from_pybullet(rgb_top, width=512, height=512)
        img_side = self.safe_image_from_pybullet(rgb_side, width=512, height=512)

        img_top.save(topdown_path)
        img_side.save(side_path)


    def close(self) -> None:
        p.disconnect()


if __name__ == "__main__":
    import torch
    import sys
    import os
    import time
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
    dataset = VisualServoingDataset(
        data_dir='.',
        labels_file='./processed_data/train_labels.csv',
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
    
    print("Starting live visual servoing demo...")
    print("Controls:")
    print("  - SPACE: Take action with current prediction")
    print("  - R: Reset cube to random position")
    print("  - S: Save current view")
    print("  - Q: Quit")
    
    env = CubeEnvironment(gui=True)
    current_pose = [0.2, 0.2]  # Start away from goal
    step_count = 0
    max_steps = 20
    
    while True:
        # Reset environment
        env.reset(start_pos=[current_pose[0], current_pose[1], 0.02])
        
        # Render current view
        temp_image_path = "temp_current_view.png"
        env.render_views(
            topdown_path="temp_top_view.png",
            side_path=temp_image_path,
            use_static_side=True
        )
        
        # Load and preprocess image
        image = Image.open(temp_image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0)  # Add batch dimension
        
        # Debug: Check input tensor stats
        print(f"Input tensor shape: {input_tensor.shape}")
        print(f"Input tensor range: [{input_tensor.min():.3f}, {input_tensor.max():.3f}]")
        print(f"Input tensor mean: {input_tensor.mean():.3f}")
        
        # Get model prediction
        with torch.no_grad():
            predicted_action = model(input_tensor)
            # Debug: Print raw model output
            print(f"Raw model output: {predicted_action[0].numpy()}")
            # Denormalize the action
            denormalized_action = dataset.denormalize_action(predicted_action)
            delta_x, delta_y = denormalized_action[0].numpy()
            print(f"After denormalization: [{delta_x:.6f}, {delta_y:.6f}]")
        
        # Calculate distance to goal
        goal_pos = env.goal_position[:2]  # x, y only
        current_pos = np.array(current_pose)
        distance_to_goal = np.linalg.norm(current_pos - goal_pos)
        
        # Display current state
        print(f"\n--- Step {step_count + 1}/{max_steps} ---")
        print(f"Current position: [{current_pose[0]:.3f}, {current_pose[1]:.3f}]")
        print(f"Goal position: [{goal_pos[0]:.3f}, {goal_pos[1]:.3f}]")
        print(f"Distance to goal: {distance_to_goal:.3f}")
        print(f"Model prediction: Δx={delta_x:.3f}, Δy={delta_y:.3f}")
        
        # Check if goal reached
        if distance_to_goal < 0.1:
            print("🎉 GOAL REACHED! 🎉")
            input("Press Enter to start new episode...")
            current_pose = [np.random.uniform(-0.2, 0.8), np.random.uniform(-0.2, 0.8)]
            step_count = 0
            continue
        
        # Check if max steps reached
        if step_count >= max_steps:
            print("⏰ Max steps reached. Starting new episode...")
            current_pose = [np.random.uniform(-0.2, 0.8), np.random.uniform(-0.2, 0.8)]
            step_count = 0
            continue
        
        # Wait for user input
        action = input("Action [SPACE=step, R=reset, S=save, Q=quit]: ").strip().lower()
        
        if action == 'q':
            break
        elif action == 'r':
            current_pose = [np.random.uniform(0.0, 0.8), np.random.uniform(0.0, 0.8)]
            step_count = 0
            print("Reset to random position!")
            continue
        elif action == 's':
            save_path = f"demo_step_{step_count:03d}.png"
            env.render_views(topdown_path=save_path, side_path=f"demo_side_{step_count:03d}.png")
            print(f"Saved views to {save_path}")
            continue
        elif action == '' or action == ' ':  # SPACE or Enter
            # Apply predicted action
            current_pose = [current_pose[0] + delta_x, current_pose[1] + delta_y]
            step_count += 1
        else:
            print("Invalid input. Use SPACE, R, S, or Q")
    
    env.close()
    print("Demo finished!")