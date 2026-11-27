from src.training.config import TrainingConfig, DistillationConfig

experiments = [
    TrainingConfig(
        method="supervised",
        model_n=5,
        channels=(32, 64, 128, 256),
        run_name="teacher-resnet32x4",
        epochs=150,
        early_stopping_enabled=True,
        patience=30,
        learning_rate=0.1,
        milestones=(75, 112),
        gamma=0.1,
    )
]
