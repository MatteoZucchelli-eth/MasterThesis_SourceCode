VLAs get a robot to the right place. They don't get it to the right millimetre.

For my Master's thesis at ETH Zurich's Mobile Robotics Lab, I fine-tuned NVIDIA's GR00T N1.7 and deployed it on a free-standing Unitree G1 with a drill on its wrist. The task: place the bit on a target given in plain language, like "the green square, not the red triangle."

What I found: the VLA is excellent at understanding the instruction and bringing the tool to the right target in a scene it has never seen. But once the bit touches the wall, it can't hold it within the few millimetres you need to start drilling.

So I split the job. The VLA handles the approach, then a perception model and planned motion take over for the final positioning. When this hybrid reached the target, it placed the bit precisely almost every time.

Thanks to Prof. Stefan Leutenegger, Micha Bosshart, Joshua Näf and Alexander Hansson.

🎥 The real G1 going for the green square (2x speed).

https://github.com/user-attachments/assets/8cc53e64-a4ae-4ebc-86d6-9e5704fef70b
