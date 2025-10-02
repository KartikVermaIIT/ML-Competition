"""
Open source video generation component for the MMU-RAG system.
Only uses locally downloadable and runnable models.
"""

import logging
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class VideoGenerator:
    """Open source video generation with high-quality procedural animations."""
    
    def __init__(self, config: Dict):
        """Initialize the video generator with only local components."""
        self.config = config
        self.generation_config = config['models']['video_generation']
        self.output_config = config['evaluation']
        
        # Setup output directory
        self.output_dir = Path(self.output_config['output_dir']) / self.output_config['static_eval']['video_folder']
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Only use local procedural generation
        self.model_type = 'enhanced_procedural'
        self._setup_visual_assets()
        
        logger.info(f"Open source video generator initialized")
    
    def _setup_visual_assets(self):
        """Setup visual assets for high-quality video generation."""
        # Define color schemes for different topics
        self.color_schemes = {
            'ai': [(75, 0, 130), (148, 0, 211), (138, 43, 226)],      # Purple theme
            'ml': [(0, 100, 0), (50, 205, 50), (34, 139, 34)],        # Green theme
            'cv': [(30, 144, 255), (0, 191, 255), (135, 206, 250)],   # Blue theme
            'nlp': [(255, 165, 0), (255, 140, 0), (255, 69, 0)],      # Orange theme
            'robotics': [(220, 20, 60), (255, 69, 0), (255, 99, 71)], # Red theme
            'data': [(138, 43, 226), (75, 0, 130), (106, 90, 205)],   # Data science
            'default': [(70, 130, 180), (100, 149, 237), (176, 196, 222)] # Steel blue
        }
        
        # Animation patterns
        self.animation_types = {
            'neural_network': self._add_neural_network_animation,
            'data_flow': self._add_data_flow_animation,
            'vision_processing': self._add_vision_animation,
            'algorithm_steps': self._add_algorithm_animation,
            'tech_abstract': self._add_tech_animation,
            'learning_process': self._add_learning_animation,
            'data_analysis': self._add_data_analysis_animation
        }
    
    def generate(self, query: str, context: List[Dict], query_id: Optional[str] = None) -> str:
        """Generate high-quality video response using only open source methods."""
        try:
            # Create output filename
            if query_id:
                video_filename = f"video_{query_id}.mp4"
            else:
                import hashlib
                query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
                video_filename = f"video_{query_hash}.mp4"
            
            video_path = self.output_dir / video_filename
            
            # Generate enhanced procedural video
            self._generate_enhanced_video(query, context, video_path)
            
            logger.info(f"Generated open source video: {video_path}")
            return str(video_path)
            
        except Exception as e:
            logger.error(f"Error generating video: {str(e)}")
            return self._create_simple_video(query_id or "error")
    
    def _generate_enhanced_video(self, query: str, context: List[Dict], output_path: Path):
        """Generate high-quality procedural video with smart animations."""
        # Analyze query to determine best visualization
        topic = self._classify_topic(query)
        animation_type = self._select_animation_type(query, topic)
        colors = self.color_schemes.get(topic, self.color_schemes['default'])
        
        # Video parameters - higher quality
        fps = self.generation_config.get('fps', 15)  # Smooth animation
        duration = 8  # Longer for better content
        total_frames = fps * duration
        width, height = 720, 540  # Higher resolution
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        try:
            # Generate frames with smooth animations
            for frame_idx in range(total_frames):
                frame = self._create_enhanced_frame(
                    query, context, frame_idx, total_frames, 
                    colors, topic, animation_type, width, height
                )
                out.write(frame)
            
            out.release()
            logger.info(f"Enhanced video created: {output_path}")
            
        except Exception as e:
            out.release()
            logger.error(f"Frame generation failed: {e}")
            # Create simple fallback video
            self._create_simple_video_file(query, output_path)
    
    def _classify_topic(self, query: str) -> str:
        """Classify the topic for appropriate styling."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['artificial intelligence', 'ai', 'intelligent', 'agi']):
            return 'ai'
        elif any(word in query_lower for word in ['machine learning', 'ml', 'training', 'model', 'supervised', 'unsupervised']):
            return 'ml'
        elif any(word in query_lower for word in ['computer vision', 'cv', 'image', 'visual', 'cnn', 'detection']):
            return 'cv'
        elif any(word in query_lower for word in ['natural language', 'nlp', 'text', 'language', 'transformer']):
            return 'nlp'
        elif any(word in query_lower for word in ['robot', 'autonomous', 'control', 'robotics']):
            return 'robotics'
        elif any(word in query_lower for word in ['data', 'dataset', 'analysis', 'statistics', 'mining']):
            return 'data'
        else:
            return 'default'
    
    def _select_animation_type(self, query: str, topic: str) -> str:
        """Select the best animation type for the query."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['neural', 'network', 'deep learning', 'neuron']):
            return 'neural_network'
        elif any(word in query_lower for word in ['data', 'flow', 'process', 'pipeline', 'stream']):
            return 'data_flow'
        elif any(word in query_lower for word in ['vision', 'image', 'detect', 'recognize', 'see']):
            return 'vision_processing'
        elif any(word in query_lower for word in ['algorithm', 'step', 'method', 'approach', 'procedure']):
            return 'algorithm_steps'
        elif any(word in query_lower for word in ['learn', 'training', 'optimization', 'gradient']):
            return 'learning_process'
        elif any(word in query_lower for word in ['analysis', 'pattern', 'classification', 'clustering']):
            return 'data_analysis'
        else:
            return 'tech_abstract'
    
    def _create_enhanced_frame(self, query: str, context: List[Dict], frame_idx: int, 
                             total_frames: int, colors: List, topic: str, animation_type: str,
                             width: int, height: int) -> np.ndarray:
        """Create a high-quality animated frame."""
        # Create base frame with gradient
        frame = self._create_gradient_background(width, height, colors, frame_idx, total_frames)
        
        # Add main animation
        animation_func = self.animation_types.get(animation_type, self._add_tech_animation)
        animation_func(frame, frame_idx, total_frames, colors)
        
        # Add secondary elements
        self._add_particle_effects(frame, frame_idx, total_frames, colors)
        
        # Add content-aware text
        self._add_smart_text_overlay(frame, query, context, frame_idx, total_frames)
        
        # Add progress indicator
        self._add_progress_indicator(frame, frame_idx, total_frames, colors)
        
        return frame
    
    def _create_gradient_background(self, width: int, height: int, colors: List, 
                                  frame_idx: int, total_frames: int) -> np.ndarray:
        """Create animated gradient background."""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Animate between colors
        progress = (frame_idx / total_frames) % 1.0
        wave = 0.5 + 0.5 * np.sin(progress * 4 * np.pi)
        
        color1 = colors[0]
        color2 = colors[1] if len(colors) > 1 else colors[0]
        color3 = colors[2] if len(colors) > 2 else color2
        
        for y in range(height):
            # Create vertical gradient with animation
            gradient_progress = (y / height) + wave * 0.2
            gradient_progress = max(0, min(1, gradient_progress))
            
            # Interpolate between multiple colors
            if gradient_progress < 0.5:
                t = gradient_progress * 2
                pixel_color = [
                    int(color1[i] + (color2[i] - color1[i]) * t)
                    for i in range(3)
                ]
            else:
                t = (gradient_progress - 0.5) * 2
                pixel_color = [
                    int(color2[i] + (color3[i] - color2[i]) * t)
                    for i in range(3)
                ]
            
            frame[y, :] = pixel_color
        
        return frame
    
    def _add_neural_network_animation(self, frame: np.ndarray, frame_idx: int, 
                                    total_frames: int, colors: List):
        """Add sophisticated neural network visualization."""
        height, width = frame.shape[:2]
        
        # Network structure
        layers = [8, 12, 10, 6, 3]
        layer_spacing = width // (len(layers) + 1)
        
        # Draw connections first (behind nodes)
        for layer_idx in range(len(layers) - 1):
            x1 = layer_spacing * (layer_idx + 1)
            x2 = layer_spacing * (layer_idx + 2)
            
            for i in range(layers[layer_idx]):
                y1 = height // (layers[layer_idx] + 1) * (i + 1)
                for j in range(layers[layer_idx + 1]):
                    y2 = height // (layers[layer_idx + 1] + 1) * (j + 1)
                    
                    # Animate connection strength
                    phase = frame_idx * 0.15 + layer_idx + i * 0.3 + j * 0.5
                    strength = 0.5 + 0.5 * np.sin(phase)
                    
                    if strength > 0.4:
                        alpha = int(strength * 120)
                        thickness = 2 if strength > 0.8 else 1
                        color = [min(255, int(c + alpha * 0.5)) for c in colors[0]]
                        cv2.line(frame, (x1, y1), (x2, y2), color, thickness)
        
        # Draw nodes with activation patterns
        for layer_idx, node_count in enumerate(layers):
            x = layer_spacing * (layer_idx + 1)
            
            for node_idx in range(node_count):
                y = height // (node_count + 1) * (node_idx + 1)
                
                # Animate node activation with wave propagation
                wave_phase = frame_idx * 0.2 - layer_idx * 10
                activation = 0.3 + 0.7 * abs(np.sin(wave_phase + node_idx * 0.3))
                
                # Node size and color based on activation
                base_radius = 10
                radius = int(base_radius + activation * 8)
                
                # Create pulsing effect with multiple layers
                inner_color = [min(255, int(c * (0.4 + activation * 0.6))) for c in colors[2]]
                outer_color = colors[1]
                
                # Draw multiple rings for depth
                cv2.circle(frame, (x, y), radius + 4, outer_color, 2)
                cv2.circle(frame, (x, y), radius, inner_color, -1)
                
                # Add glow effect for highly active nodes
                if activation > 0.7:
                    glow_radius = radius + 8
                    glow_color = [min(255, int(c * 0.4)) for c in colors[2]]
                    cv2.circle(frame, (x, y), glow_radius, glow_color, 1)
                
                # Add activation value text for input/output layers
                if layer_idx == 0 or layer_idx == len(layers) - 1:
                    act_text = f"{activation:.1f}"
                    cv2.putText(frame, act_text, (x - 10, y + radius + 15), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[2], 1)
    
    def _add_data_flow_animation(self, frame: np.ndarray, frame_idx: int, 
                               total_frames: int, colors: List):
        """Add animated data flow visualization."""
        height, width = frame.shape[:2]
        
        # Create multiple data streams with different paths
        streams = [
            {'y_base': height // 4, 'speed': 4, 'amplitude': 15},
            {'y_base': height // 2, 'speed': 3, 'amplitude': 20},
            {'y_base': 3 * height // 4, 'speed': 5, 'amplitude': 10}
        ]
        
        for stream_idx, stream in enumerate(streams):
            y_base = stream['y_base']
            speed = stream['speed']
            amplitude = stream['amplitude']
            
            # Create flowing particles
            for particle_idx in range(20):
                # Calculate particle position
                offset = particle_idx * 35
                x = int((frame_idx * speed + offset) % (width + 100) - 50)
                
                if -30 <= x <= width + 30:
                    # Add wave motion with multiple frequencies
                    wave1 = amplitude * np.sin(frame_idx * 0.1 + particle_idx * 0.5)
                    wave2 = amplitude * 0.3 * np.sin(frame_idx * 0.15 + particle_idx * 0.8)
                    y = int(y_base + wave1 + wave2)
                    
                    # Particle properties with size variation
                    size_phase = frame_idx * 0.1 + particle_idx
                    size = 5 + int(4 * abs(np.sin(size_phase)))
                    
                    # Color variation based on position
                    color_progress = (particle_idx / 20) % 1.0
                    particle_color = self._interpolate_colors(colors[1], colors[2], color_progress)
                    
                    if 0 <= y < height:
                        cv2.circle(frame, (x, y), size, particle_color, -1)
                        
                        # Add enhanced trail effect
                        for trail_idx in range(5):
                            trail_x = x - (trail_idx + 1) * 6
                            if trail_x >= 0:
                                trail_size = max(1, size - trail_idx)
                                trail_alpha = 1.0 - (trail_idx * 0.2)
                                trail_color = [int(c * trail_alpha) for c in particle_color]
                                cv2.circle(frame, (trail_x, y), trail_size, trail_color, -1)
        
        # Add data processing nodes with enhanced visualization
        node_positions = [(width//6, height//3), (width//2, height//2), (5*width//6, 2*height//3)]
        for i, (nx, ny) in enumerate(node_positions):
            # Animate processing activity
            activity = 0.5 + 0.5 * np.sin(frame_idx * 0.25 + i * np.pi / 3)
            
            # Draw processing node with multiple layers
            node_size = int(30 + activity * 15)
            cv2.circle(frame, (nx, ny), node_size + 5, colors[0], 3)
            cv2.circle(frame, (nx, ny), node_size, colors[2], -1)
            cv2.circle(frame, (nx, ny), int(node_size * 0.7), colors[1], 2)
            
            # Add rotating processing indicators
            for j in range(12):
                angle = frame_idx * 0.15 + j * np.pi / 6
                indicator_x = int(nx + (node_size + 20) * np.cos(angle))
                indicator_y = int(ny + (node_size + 20) * np.sin(angle))
                indicator_size = 3 if j % 3 == 0 else 2
                cv2.circle(frame, (indicator_x, indicator_y), indicator_size, colors[1], -1)
    
    def _add_vision_animation(self, frame: np.ndarray, frame_idx: int, 
                            total_frames: int, colors: List):
        """Add computer vision processing animation."""
        height, width = frame.shape[:2]
        
        # Enhanced scanning grid
        grid_spacing = 30
        scan_progress = (frame_idx / total_frames) % 1.0
        
        # Draw grid with scanning effect
        for x in range(0, width, grid_spacing):
            for y in range(0, height, grid_spacing):
                # Distance from scan line
                scan_y = int(scan_progress * height)
                distance = abs(y - scan_y)
                
                if distance < 60:
                    intensity = 1.0 - (distance / 60.0)
                    grid_color = [int(c * intensity) for c in colors[1]]
                    
                    # Draw grid cell with varying opacity
                    if intensity > 0.3:
                        cv2.rectangle(frame, (x, y), (x + grid_spacing - 2, y + grid_spacing - 2), 
                                    grid_color, 1)
                        
                        # Add corner dots for active cells
                        if intensity > 0.7:
                            cv2.circle(frame, (x + 2, y + 2), 2, colors[2], -1)
        
        # Add enhanced detection boxes
        detection_boxes = [
            {'pos': (80, 60, 140, 120), 'confidence_base': 0.8, 'label': 'Object'},
            {'pos': (280, 120, 120, 100), 'confidence_base': 0.6, 'label': 'Feature'},
            {'pos': (450, 180, 100, 140), 'confidence_base': 0.9, 'label': 'Pattern'}
        ]
        
        for i, box_data in enumerate(detection_boxes):
            bx, by, bw, bh = box_data['pos']
            base_conf = box_data['confidence_base']
            label = box_data['label']
            
            # Animate detection confidence
            phase = frame_idx * 0.12 + i * 2
            confidence = base_conf + 0.2 * np.sin(phase)
            confidence = max(0.3, min(1.0, confidence))
            
            if confidence > 0.4:
                # Box color based on confidence
                box_color = self._interpolate_colors(colors[0], colors[2], confidence)
                
                # Draw detection box with thickness based on confidence
                thickness = int(2 + confidence * 2)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), box_color, thickness)
                
                # Add enhanced corner markers
                corner_size = int(12 + confidence * 8)
                cv2.line(frame, (bx, by), (bx + corner_size, by), box_color, 4)
                cv2.line(frame, (bx, by), (bx, by + corner_size), box_color, 4)
                cv2.line(frame, (bx + bw, by), (bx + bw - corner_size, by), box_color, 4)
                cv2.line(frame, (bx + bw, by), (bx + bw, by + corner_size), box_color, 4)
                cv2.line(frame, (bx, by + bh), (bx + corner_size, by + bh), box_color, 4)
                cv2.line(frame, (bx, by + bh), (bx, by + bh - corner_size), box_color, 4)
                cv2.line(frame, (bx + bw, by + bh), (bx + bw - corner_size, by + bh), box_color, 4)
                cv2.line(frame, (bx + bw, by + bh), (bx + bw, by + bh - corner_size), box_color, 4)
                
                # Add confidence and label text
                conf_text = f"{label}: {confidence:.2f}"
                cv2.putText(frame, conf_text, (bx, by - 8), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
        
        # Add enhanced scanning line with effects
        scan_y = int(scan_progress * height)
        # Main scan line
        cv2.line(frame, (0, scan_y), (width, scan_y), colors[2], 3)
        # Glow effect
        cv2.line(frame, (0, scan_y - 1), (width, scan_y - 1), [c//2 for c in colors[2]], 1)
        cv2.line(frame, (0, scan_y + 1), (width, scan_y + 1), [c//2 for c in colors[2]], 1)
    
    def _add_algorithm_animation(self, frame: np.ndarray, frame_idx: int, 
                               total_frames: int, colors: List):
        """Add algorithm step visualization."""
        height, width = frame.shape[:2]
        
        # Create enhanced flowchart animation
        steps = 6
        step_height = height // (steps + 1)
        step_width = 150
        step_x = width // 2 - step_width // 2
        
        # Animate step execution with phases
        cycle_length = total_frames // 2
        current_step = int((frame_idx % cycle_length) / cycle_length * steps)
        
        step_labels = ["Input", "Process", "Analyze", "Compute", "Optimize", "Output"]
        
        for step_idx in range(steps):
            y = step_height * (step_idx + 1)
            
            # Step state
            is_active = step_idx == current_step
            is_completed = step_idx < current_step
            
            # Color selection
            if is_active:
                step_color = colors[2]
                border_color = colors[1]
            elif is_completed:
                step_color = colors[1]
                border_color = colors[0]
            else:
                step_color = colors[0]
                border_color = [c//2 for c in colors[0]]
            
            # Draw step box with glow effect if active
            if is_active:
                glow_size = int(5 + 3 * abs(np.sin(frame_idx * 0.3)))
                cv2.rectangle(frame, (step_x - glow_size, y - 25 - glow_size), 
                            (step_x + step_width + glow_size, y + 5 + glow_size), 
                            border_color, 2)
            
            cv2.rectangle(frame, (step_x, y - 20), (step_x + step_width, y), step_color, -1)
            cv2.rectangle(frame, (step_x, y - 20), (step_x + step_width, y), border_color, 3)
            
            # Step label
            label = step_labels[step_idx] if step_idx < len(step_labels) else f"Step {step_idx + 1}"
            cv2.putText(frame, label, (step_x + 15, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Connect steps with animated arrows
            if step_idx < steps - 1:
                arrow_start = (step_x + step_width // 2, y)
                arrow_end = (step_x + step_width // 2, y + step_height - 20)
                
                # Animate arrow based on progress
                if is_completed or (is_active and frame_idx % 20 > 10):
                    cv2.arrowedLine(frame, arrow_start, arrow_end, border_color, 3, tipLength=0.3)
                
                # Add flow particles for active connections
                if is_completed:
                    particle_y = arrow_start[1] + int((frame_idx * 2) % (arrow_end[1] - arrow_start[1]))
                    cv2.circle(frame, (arrow_start[0], particle_y), 3, colors[2], -1)
    
    def _add_learning_animation(self, frame: np.ndarray, frame_idx: int, 
                              total_frames: int, colors: List):
        """Add machine learning process animation."""
        height, width = frame.shape[:2]
        center_x, center_y = width // 2, height // 2
        
        # Learning curve visualization
        curve_points = []
        for i in range(width):
            # Sigmoid-like learning curve
            x_norm = (i - width // 4) / (width // 2)
            progress = min(frame_idx / (total_frames * 0.8), 1.0)
            
            if i / width <= progress:
                y_offset = 100 * (1 / (1 + np.exp(-3 * x_norm)) - 0.5)
                y = int(center_y + y_offset)
                curve_points.append((i, y))
        
        # Draw learning curve
        if len(curve_points) > 1:
            for i in range(1, len(curve_points)):
                cv2.line(frame, curve_points[i-1], curve_points[i], colors[2], 3)
        
        # Add data points being learned
        num_points = 20
        for i in range(num_points):
            if i / num_points <= frame_idx / total_frames:
                angle = i * 2 * np.pi / num_points
                radius = 80 + 30 * np.sin(frame_idx * 0.1 + i)
                x = int(center_x + radius * np.cos(angle))
                y = int(center_y + radius * np.sin(angle))
                
                # Point classification with color
                classification = int(np.sin(angle * 2) > 0)
                point_color = colors[1] if classification else colors[0]
                cv2.circle(frame, (x, y), 6, point_color, -1)
                cv2.circle(frame, (x, y), 8, colors[2], 2)
        
        # Add loss/accuracy text
        epoch = int(frame_idx / total_frames * 100)
        accuracy = min(0.95, 0.5 + (frame_idx / total_frames) * 0.45)
        
        cv2.putText(frame, f"Epoch: {epoch}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[2], 2)
        cv2.putText(frame, f"Accuracy: {accuracy:.2f}", (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[2], 2)
    
    def _add_data_analysis_animation(self, frame: np.ndarray, frame_idx: int, 
                                   total_frames: int, colors: List):
        """Add data analysis visualization."""
        height, width = frame.shape[:2]
        
        # Create data clusters
        clusters = [
            {'center': (width//4, height//3), 'size': 15, 'points': 25},
            {'center': (3*width//4, height//3), 'size': 20, 'points': 30},
            {'center': (width//2, 2*height//3), 'size': 18, 'points': 28}
        ]
        
        for cluster_idx, cluster in enumerate(clusters):
            cx, cy = cluster['center']
            size = cluster['size']
            num_points = cluster['points']
            
            # Animate cluster formation
            formation_progress = min(1.0, frame_idx / (total_frames * 0.6))
            
            for point_idx in range(num_points):
                if point_idx / num_points <= formation_progress:
                    # Random point around cluster center
                    angle = point_idx * 2 * np.pi / num_points + frame_idx * 0.01
                    distance = size * (0.5 + 0.5 * np.random.random())
                    
                    px = int(cx + distance * np.cos(angle))
                    py = int(cy + distance * np.sin(angle))
                    
                    # Point color based on cluster
                    point_color = colors[cluster_idx % len(colors)]
                    cv2.circle(frame, (px, py), 4, point_color, -1)
            
            # Draw cluster boundary
            if formation_progress > 0.5:
                boundary_radius = int(size * 1.5)
                cv2.circle(frame, (cx, cy), boundary_radius, colors[cluster_idx % len(colors)], 2)
                
                # Add cluster label
                label = f"Cluster {cluster_idx + 1}"
                cv2.putText(frame, label, (cx - 30, cy - boundary_radius - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[cluster_idx % len(colors)], 2)
        
        # Add analysis metrics
        if frame_idx > total_frames * 0.7:
            metrics = [
                "Silhouette Score: 0.82",
                "Inertia: 234.56",
                "Clusters Found: 3"
            ]
            
            for i, metric in enumerate(metrics):
                cv2.putText(frame, metric, (20, height - 60 + i * 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[2], 2)
    
    def _add_tech_animation(self, frame: np.ndarray, frame_idx: int, 
                          total_frames: int, colors: List):
        """Add generic technology animation."""
        height, width = frame.shape[:2]
        center_x, center_y = width // 2, height // 2
        
        # Enhanced rotating geometric shapes
        for i in range(4):
            radius = 50 + i * 35
            rotation = frame_idx * 0.03 * (1 + i * 0.3)
            sides = 6 + i
            
            # Calculate polygon points
            points = []
            for j in range(sides):
                angle = rotation + j * 2 * np.pi / sides
                x = int(center_x + radius * np.cos(angle))
                y = int(center_y + radius * np.sin(angle))
                points.append([x, y])
            
            points = np.array(points, np.int32)
            
            # Draw with varying opacity and thickness
            color_idx = i % len(colors)
            thickness = 3 - i
            cv2.polylines(frame, [points], True, colors[color_idx], thickness)
            
            # Add vertex highlights
            for point in points:
                cv2.circle(frame, tuple(point), 3, colors[color_idx], -1)
            
            # Add connecting lines to center for middle rings
            if i == 1 or i == 2:
                for point in points[::2]:  # Every other point
                    alpha = 0.5 + 0.5 * np.sin(frame_idx * 0.1 + i)
                    line_color = [int(c * alpha) for c in colors[color_idx]]
                    cv2.line(frame, (center_x, center_y), tuple(point), line_color, 1)
        
        # Enhanced central pulse with multiple layers
        pulse_phase = frame_idx * 0.15
        pulse_radius = int(25 + 20 * abs(np.sin(pulse_phase)))
        
        # Multiple pulse layers
        for layer in range(3):
            layer_radius = pulse_radius + layer * 8
            layer_alpha = 1.0 - layer * 0.3
            layer_color = [int(c * layer_alpha) for c in colors[2]]
            thickness = 3 - layer if layer < 2 else -1
            cv2.circle(frame, (center_x, center_y), layer_radius, layer_color, thickness)
        
        # Add orbiting elements
        for i in range(6):
            orbit_angle = frame_idx * 0.08 + i * np.pi / 3
            orbit_radius = 120
            orbit_x = int(center_x + orbit_radius * np.cos(orbit_angle))
            orbit_y = int(center_y + orbit_radius * np.sin(orbit_angle))
            
            element_size = 4 + int(2 * abs(np.sin(orbit_angle)))
            cv2.circle(frame, (orbit_x, orbit_y), element_size, colors[1], -1)
    
    def _add_particle_effects(self, frame: np.ndarray, frame_idx: int, 
                            total_frames: int, colors: List):
        """Add enhanced particle effects."""
        height, width = frame.shape[:2]
        
        # Enhanced floating particles with multiple types
        particle_types = [
            {'count': 15, 'speed': 0.01, 'size_range': (1, 3), 'alpha_range': (0.3, 0.7)},
            {'count': 10, 'speed': 0.015, 'size_range': (2, 5), 'alpha_range': (0.2, 0.5)},
            {'count': 8, 'speed': 0.008, 'size_range': (3, 6), 'alpha_range': (0.1, 0.4)}
        ]
        
        for type_idx, particle_type in enumerate(particle_types):
            for i in range(particle_type['count']):
                # Particle position with complex drift patterns
                x_drift = width * 0.7 * np.sin(frame_idx * particle_type['speed'] + i)
                y_drift = height * 0.7 * np.cos(frame_idx * particle_type['speed'] * 0.8 + i * 1.5)
                
                x = int((x_drift + width / 2) % width)
                y = int((y_drift + height / 2) % height)
                
                # Particle properties with variation
                size_phase = frame_idx * 0.05 + i + type_idx
                size_min, size_max = particle_type['size_range']
                size = size_min + int((size_max - size_min) * abs(np.sin(size_phase)))
                
                alpha_min, alpha_max = particle_type['alpha_range']
                alpha = alpha_min + (alpha_max - alpha_min) * abs(np.sin(frame_idx * 0.03 + i))
                
                particle_color = [int(c * alpha) for c in colors[(type_idx + 2) % len(colors)]]
                cv2.circle(frame, (x, y), size, particle_color, -1)
    
    def _add_smart_text_overlay(self, frame: np.ndarray, query: str, context: List[Dict], 
                              frame_idx: int, total_frames: int):
        """Add intelligent text overlay with key information."""
        height, width = frame.shape[:2]
        
        # Extract key terms from context
        key_terms = self._extract_key_terms(query, context)
        
        # Animate text appearance
        text_progress = min(1.0, frame_idx / (total_frames * 0.4))
        
        if text_progress > 0:
            # Main query text with word wrapping
            query_words = query.split()
            lines = []
            current_line = ""
            
            for word in query_words:
                test_line = current_line + " " + word if current_line else word
                if len(test_line) <= 50:
                    current_line = test_line
                else:
                    if current_line:
                        lines.append(current_line)
                    current_line = word
            
            if current_line:
                lines.append(current_line)
            
            # Limit to 3 lines
            lines = lines[:3]
            
            # Semi-transparent background with enhanced styling
            overlay = frame.copy()
            bg_height = 25 * len(lines) + 40
            cv2.rectangle(overlay, (10, height - bg_height - 10), (width - 10, height - 10), 
                         (0, 0, 0), -1)
            cv2.addWeighted(frame, 0.75, overlay, 0.25, 0, frame)
            
            # Draw border
            cv2.rectangle(frame, (10, height - bg_height - 10), (width - 10, height - 10), 
                         (100, 100, 100), 2)
            
            # Main text lines
            for i, line in enumerate(lines):
                y_pos = height - bg_height + 15 + i * 25
                cv2.putText(frame, line, (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Key terms with enhanced styling
            if key_terms and frame_idx > total_frames * 0.5:
                terms_text = "Key concepts: " + ", ".join(key_terms[:4])
                terms_y = height - bg_height + 15 + len(lines) * 25
                cv2.putText(frame, terms_text, (20, terms_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    def _add_progress_indicator(self, frame: np.ndarray, frame_idx: int, 
                              total_frames: int, colors: List):
        """Add enhanced progress indicator."""
        height, width = frame.shape[:2]
        
        progress = frame_idx / total_frames
        bar_width = width - 60
        bar_height = 8
        bar_x = 30
        bar_y = 25
        
        # Background bar with border
        cv2.rectangle(frame, (bar_x - 2, bar_y - 2), (bar_x + bar_width + 2, bar_y + bar_height + 2), 
                     (100, 100, 100), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                     (30, 30, 30), -1)
        
        # Progress bar with gradient effect
        progress_width = int(bar_width * progress)
        if progress_width > 0:
            # Create gradient progress bar
            for x in range(progress_width):
                gradient_progress = x / progress_width if progress_width > 0 else 0
                bar_color = self._interpolate_colors(colors[1], colors[2], gradient_progress)
                cv2.line(frame, (bar_x + x, bar_y), (bar_x + x, bar_y + bar_height), bar_color, 1)
        
        # Progress text
        progress_text = f"{int(progress * 100)}%"
        cv2.putText(frame, progress_text, (bar_x + bar_width - 40, bar_y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[2], 2)
    
    def _extract_key_terms(self, query: str, context: List[Dict]) -> List[str]:
        """Extract key terms from query and context."""
        # Enhanced keyword extraction
        important_words = set()
        
        # Technical terms to prioritize
        tech_terms = {
            'machine learning', 'deep learning', 'neural network', 'artificial intelligence',
            'computer vision', 'natural language', 'algorithm', 'model', 'training',
            'classification', 'regression', 'clustering', 'optimization', 'gradient'
        }
        
        # From query
        query_lower = query.lower()
        for term in tech_terms:
            if term in query_lower:
                important_words.add(term.replace(' ', '_'))
        
        # Extract individual words
        query_words = [word.lower().strip('.,!?') for word in query.split() 
                      if len(word) > 3 and word.lower() not in ['this', 'that', 'with', 'from', 'what', 'how']]
        important_words.update(query_words[:3])
        
        # From context
        if context:
            for doc in context[:2]:
                text = doc.get('text', '').lower()
                for term in tech_terms:
                    if term in text:
                        important_words.add(term.replace(' ', '_'))
        
        return list(important_words)[:6]
    
    def _interpolate_colors(self, color1: tuple, color2: tuple, t: float) -> tuple:
        """Interpolate between two colors."""
        t = max(0, min(1, t))  # Clamp t to [0, 1]
        return tuple(int(c1 + (c2 - c1) * t) for c1, c2 in zip(color1, color2))
    
    def _create_simple_video(self, query_id: str) -> str:
        """Create a simple fallback video."""
        video_filename = f"video_{query_id}_simple.mp4"
        video_path = self.output_dir / video_filename
        
        self._create_simple_video_file("Open source video generation", video_path)
        return str(video_path)
    
    def _create_simple_video_file(self, text: str, output_path: Path):
        """Create a simple video file with text."""
        width, height = 640, 480
        fps = 10
        duration = 4
        total_frames = fps * duration
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        try:
            for frame_idx in range(total_frames):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[:] = (50, 50, 70)  # Dark blue-gray background
                
                # Add animated text
                text_alpha = 0.5 + 0.5 * abs(np.sin(frame_idx * 0.2))
                text_color = (int(255 * text_alpha), int(255 * text_alpha), int(255 * text_alpha))
                
                cv2.putText(frame, text[:40], (50, height // 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)
                
                out.write(frame)
            
            out.release()
            
        except Exception as e:
            out.release()
            logger.error(f"Simple video creation failed: {e}")
