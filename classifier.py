# classifier.py
import numpy as np
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

def build_inception_resnet_v2(input_shape=(299,299,3), num_classes=2, dropout_rate=0.5, dense_units=512, trainable_layers=50):
    base = InceptionResNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))
    # freeze all then unfreeze the top trainable_layers
    for layer in base.layers:
        layer.trainable = False
    if trainable_layers > 0:
        for layer in base.layers[-trainable_layers:]:
            layer.trainable = True
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(dense_units, activation='relu')(x)
    x = Dropout(dropout_rate*0.5)(x)
    if num_classes == 2:
        out = Dense(1, activation='sigmoid')(x)
    else:
        out = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=out)
    return model

def compile_model(model, lr=1e-4, loss=None):
    if loss is None:
        # choose loss by last layer
        if model.output_shape[-1] == 1:
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            loss = 'categorical_crossentropy'
            metrics = ['accuracy']
    opt = Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model
# classifier.py
import numpy as np
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

def build_inception_resnet_v2(input_shape=(299,299,3), num_classes=2, dropout_rate=0.5, dense_units=512, trainable_layers=50):
    base = InceptionResNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))
    # freeze all then unfreeze the top trainable_layers
    for layer in base.layers:
        layer.trainable = False
    if trainable_layers > 0:
        for layer in base.layers[-trainable_layers:]:
            layer.trainable = True
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(dense_units, activation='relu')(x)
    x = Dropout(dropout_rate*0.5)(x)
    if num_classes == 2:
        out = Dense(1, activation='sigmoid')(x)
    else:
        out = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=out)
    return model

def compile_model(model, lr=1e-4, loss=None):
    if loss is None:
        # choose loss by last layer
        if model.output_shape[-1] == 1:
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            loss = 'categorical_crossentropy'
            metrics = ['accuracy']
    opt = Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model
