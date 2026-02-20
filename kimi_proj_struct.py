# First, let me create the project structure using Python to generate all files
import os
import json

# Define the base project structure
project_name = "ai_vision_processor"
base_path = f"/home/yaye/appdev/ai_vision_processor"

# Create directory structure
directories = [
    base_path,
    f"{base_path}/src/ai_vision_processor",
    f"{base_path}/src/ai_vision_processor/core",
    f"{base_path}/src/ai_vision_processor/api",
    f"{base_path}/src/ai_vision_processor/storage",
    f"{base_path}/src/ai_vision_processor/workflow",
    f"{base_path}/src/ai_vision_processor/utils",
    f"{base_path}/tests",
    f"{base_path}/tests/unit",
    f"{base_path}/tests/integration",
    f"{base_path}/scripts",
    f"{base_path}/config",
    f"{base_path}/docs",
    f"{base_path}/storage",  # Default storage path
    f"{base_path}/data",     # Default DB path
]

for directory in directories:
    os.makedirs(directory, exist_ok=True)

print("Directory structure created successfully!")