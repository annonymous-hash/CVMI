import segmentation_models_pytorch as smp

def get_model_for_training(num_classes):
    """
    Model definition with explicit decoder channels.
    """
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b5",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
        attention_type='scse',
        decoder_channels=(256, 128, 64, 32, 16)
    )
    return model

def get_model_for_prediction(num_classes):
    """
    Same architecture as training, but weights=None (loaded from checkpoint).
    """
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b5",
        encoder_weights=None, 
        in_channels=3,
        classes=num_classes,
        attention_type='scse',
        decoder_channels=(256, 128, 64, 32, 16) 
    )
    return model