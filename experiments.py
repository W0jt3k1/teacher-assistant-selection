from src.training.config import TrainingConfig, DistillationConfig

experiments = [
    TrainingConfig(
        run_name="student-resnet8-kd-resnet32x4=randaugment",
        method="distillation",
        model_n=1,
        channels=(16, 16, 32, 64),
        epochs=150,
        seed=42,
        learning_rate=0.1,
        label_smoothing=0.1,
        early_stopping_enabled=True,
        patience=35,
        min_delta=0.001,
        milestones=(30, 60, 90, 120),
        gamma=0.3,
        distillation=DistillationConfig(
            teacher_model_n=5,
            teacher_channels=(32, 64, 128, 256),
            teacher_checkpoint=("checkpoints/teacher-resnet32x4-randaugment/best.pt"),
            alpha=0.5,
            temperature=4.0,
        ),
    ),
]
