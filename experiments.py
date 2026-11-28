from src.training.config import TrainingConfig, DistillationConfig

experiments = [
    # Teacher with stronger augmentation
    TrainingConfig(
        run_name="teacher-resnet32x4-randaugment",
        method="supervised",
        model_n=5,
        channels=(32, 64, 128, 256),
        epochs=150,
        seed=42,
        learning_rate=0.1,
        label_smoothing=0.1,
        early_stopping_enabled=True,
        patience=35,
        min_delta=0.001,
    ),
    # Student with stronger augmentation
    TrainingConfig(
        run_name="student-resnet8-randaugment",
        method="supervised",
        model_n=1,
        channels=(16, 16, 32, 64),
        epochs=150,
        seed=42,
        learning_rate=0.1,
        label_smoothing=0.1,
        early_stopping_enabled=True,
        patience=35,
        min_delta=0.001,
    ),
    # Direct knowledge distillation
    TrainingConfig(
        run_name="student-resnet8-kd-resnet32x4",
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
        distillation=DistillationConfig(
            teacher_model_n=5,
            teacher_channels=(32, 64, 128, 256),
            teacher_checkpoint=("checkpoints/teacher-resnet32x4/best.pt"),
            alpha=0.5,
            temperature=4.0,
        ),
    ),
]
