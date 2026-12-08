from src.training.config import TrainingConfig, DistillationConfig

experiments = [
    TrainingConfig(
        run_name="micro-reference-student-resnet8-kd-resnet110-repeat",
        method="distillation",
        architecture="resnet",
        model_n=1,
        channels=(16, 16, 32, 64),
        epochs=1,
        batch_size=128,
        seed=42,
        learning_rate=0.1,
        momentum=0.9,
        nesterov=True,
        weight_decay=1e-4,
        label_smoothing=0.0,
        milestones=(75, 112),
        gamma=0.1,
        checkpoint_interval=1,
        early_stopping_enabled=False,
        resume_from_checkpoint=False,
        distillation=DistillationConfig(
            teacher_model_n=18,
            teacher_channels=(16, 16, 32, 64),
            teacher_checkpoint="checkpoints/teacher-resnet110/best.pt",
            alpha=0.5,
            temperature=4.0,
        ),
    ),
]
