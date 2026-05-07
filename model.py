# filepath: model.py
"""
CNN Model Architecture for National Flag Identification
Includes transfer learning with MobileNetV2, EfficientNet, and custom CNN
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Flatten, Dropout, 
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.layers import Input, AveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
import config


def create_custom_cnn(input_shape=(224, 224, 3), num_classes=195):
    """
    Create a custom CNN model for flag identification
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    print("🏗️ Building Custom CNN Model...")
    
    model = tf.keras.Sequential([
        # Block 1
        Input(shape=input_shape),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 4
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 5
        Conv2D(512, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(512, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling2D(),
        
        # Dense layers
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    return model


def create_transfer_learning_model(base_model_name='MobileNetV2', 
                                   input_shape=(224, 224, 3), 
                                   num_classes=195,
                                   freeze_base=True):
    """
    Create a transfer learning model using pre-trained models
    
    Args:
        base_model_name: Name of the base model ('MobileNetV2', 'EfficientNetB0', 'ResNet50')
        input_shape: Shape of input images
        num_classes: Number of output classes
        freeze_base: Whether to freeze base model layers
    
    Returns:
        Compiled Keras model
    """
    print(f"🏗️ Building Transfer Learning Model ({base_model_name})...")
    
    # Select base model
    if base_model_name == 'MobileNetV2':
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    elif base_model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    elif base_model_name == 'ResNet50':
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    else:
        raise ValueError(f"Unknown base model: {base_model_name}")
    
    # Freeze base model if specified
    if freeze_base:
        base_model.trainable = False
        print("   🔒 Base model layers frozen")
    else:
        # Fine-tune from a later layer
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        print("   🔓 Base model partially unfrozen for fine-tuning")
    
    # Build model
    inputs = Input(shape=input_shape)
    x = base_model(inputs, training=True)
    x = GlobalAveragePooling2D()(x)
    
    # Add custom classification head
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    return model


def get_model(model_type='transfer', num_classes=195):
    """
    Get the appropriate model based on configuration
    
    Args:
        model_type: Type of model ('custom' or 'transfer')
        num_classes: Number of output classes
    
    Returns:
        Keras model
    """
    if model_type == 'custom':
        model = create_custom_cnn(
            input_shape=(config.IMG_SIZE[0], config.IMG_SIZE[1], 3),
            num_classes=num_classes
        )
    else:
        model = create_transfer_learning_model(
            base_model_name=config.BASE_MODEL,
            input_shape=(config.IMG_SIZE[0], config.IMG_SIZE[1], 3),
            num_classes=num_classes,
            freeze_base=True
        )
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with appropriate optimizer and loss
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for optimizer
    
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=5)]
    )
    
    return model


def get_callbacks(model_path):
    """
    Get training callbacks
    
    Args:
        model_path: Path to save the best model
    
    Returns:
        List of callbacks
    """
    callbacks = [
        # Early stopping
        EarlyStopping(
            monitor='val_accuracy',
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Model checkpoint
        ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # Reduce learning rate
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1
        ),
        
        # TensorBoard
        TensorBoard(
            log_dir=config.LOG_DIR,
            histogram_freq=1
        )
    ]
    
    return callbacks


def print_model_summary(model):
    """Print model summary"""
    print("\n" + "=" * 60)
    print("📋 MODEL SUMMARY")
    print("=" * 60)
    model.summary()
    
    # Count parameters
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print("\n" + "-" * 40)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {non_trainable_params:,}")
    print("-" * 40)


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    # Test custom CNN
    custom_model = get_model('custom', config.NUM_CLASSES)
    compile_model(custom_model, config.LEARNING_RATE)
    print_model_summary(custom_model)