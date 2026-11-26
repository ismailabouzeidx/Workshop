"""Short examples, shuffled independently of simulation and training randomness."""

from random import SystemRandom

RECORDING_EXAMPLE = (
    "Please record a Go2 moving its front right leg in a workshop and save "
    "the demonstration for VLA training."
)

EXAMPLE_PROMPTS = (
    "Train a robot to walk",
    "Train a walking policy on rough ground",
    "Teach a robot to climb stairs",
    "Try a short PPO training run",
    "Train with a larger batch size",
    "Train with fewer environments",
    "Train a policy with a new seed",
    "Check the latest training results",
    "Compare my recent training runs",
    "Check whether walking was learned",
    "Show the training configuration",
    "Cancel the latest training run",
    "Build a world with scattered obstacles",
    "Create a field with hay bales",
    "Build a warehouse with wide aisles",
    "Make a room with a wide doorway",
    "Create a small obstacle course",
    "Add a ramp to the scene",
    "Build a flight of shallow stairs",
    "Make a path between two walls",
    "Create a courtyard with a solid floor",
    "Build a room with two entrances",
    "Add a platform beside the robot",
    "Place a box in the scene",
    "Add a row of low obstacles",
    "Build a corridor with a gentle turn",
    "Create a field of small bumps",
    "Make the terrain more uneven",
    "Build a garage in Blender",
    "Generate two warehouse layouts",
    "Create a new evaluation layout",
    "Make the stairs wider",
    "Build a wall with an opening",
    "Add a clear path through the scene",
    "Create a room with scattered crates",
    "Build a simple outdoor training area",
    "Add a broad ramp and a landing",
    "Make a small stepped platform",
    "Create a flat training environment",
    "Build an environment with Blender",
    "List the robots I can spawn",
    "Add a quadruped to the scene",
    "Spawn a second robot",
    "Select another robot in the scene",
    "Show the selected robot's joint limits",
    "Inspect the selected robot",
    "Check the robot's current pose",
    "Let the robot settle on the ground",
    "Add a front-facing camera",
    "Add a camera above the scene",
    "Add a rear-facing camera",
    "Show the robot's point of view",
    "Capture an RGB-D frame",
    "Take a picture from the scene camera",
    "List the cameras in this project",
    "Record labeled images of boxes in a warehouse",
    "Show the tools I can use",
    "Inspect the current scene",
    "List the objects in this world",
    "Check the current physics state",
    "Show the available training tasks",
    "Check which robots support training",
    "Inspect the latest environment job",
    "List the worlds I have generated",
    "Validate the generated environment",
    "Check the robot spawn locations",
    "Load a generated training layout",
    "Inspect the held-out environment",
    "Search for warehouse assets",
    "Find a concrete floor material",
    "Search for a garage environment",
    "Find a daylight sky for this world",
    "Add a solid floor beneath the scene",
    "Make space around the robot's spawn",
    "Build a wide passage between crates",
    "Create a rough terrain training area",
    "Add a wall along the edge of the scene",
    "Inspect an earlier training run",
    "Validate this scene for training",
    "Show the latest camera capture",
)


def shuffled_examples():
    previous = None
    while True:
        batch = SystemRandom().sample(EXAMPLE_PROMPTS, len(EXAMPLE_PROMPTS))
        if batch[0] == previous:
            batch[0], batch[-1] = batch[-1], batch[0]
        yield from batch
        previous = batch[-1]


# Shared by project windows so navigation does not restart the same small pool.
EXAMPLE_SEQUENCE = shuffled_examples()
