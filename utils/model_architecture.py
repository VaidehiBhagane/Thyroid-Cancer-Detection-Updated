import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers

# -------- SE Block --------
@tf.keras.utils.register_keras_serializable()
class SEBlock(layers.Layer):
    def __init__(self, ratio=16, **kwargs):
        super(SEBlock, self).__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = input_shape[-1]
        self.gap = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(channels // self.ratio, activation="swish")
        self.fc2 = layers.Dense(channels, activation="sigmoid")
        self.reshape = layers.Reshape((1, 1, channels))

    def call(self, x):
        se = self.gap(x)
        se = self.fc1(se)
        se = self.fc2(se)
        se = self.reshape(se)
        return x * se
    
    def get_config(self):
        config = super(SEBlock, self).get_config()
        config.update({"ratio": self.ratio})
        return config


# -------- Avg2Max Pooling --------
@tf.keras.utils.register_keras_serializable()
class Avg2MaxPooling(layers.Layer):
    def __init__(self, pool_size=3, strides=2, padding="same", **kwargs):
        super(Avg2MaxPooling, self).__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding
        self.avg = layers.AveragePooling2D(pool_size, strides, padding)
        self.max = layers.MaxPooling2D(pool_size, strides, padding)
        self.bn = layers.BatchNormalization()

    def call(self, x):
        x = self.avg(x) - 2 * self.max(x)
        return self.bn(x)
    
    def get_config(self):
        config = super(Avg2MaxPooling, self).get_config()
        config.update({
            "pool_size": self.pool_size,
            "strides": self.strides,
            "padding": self.padding
        })
        return config


# -------- Depthwise Separable Conv --------
@tf.keras.utils.register_keras_serializable()
class DepthwiseSeparableConv(layers.Layer):
    def __init__(self, filters, kernel_size=3, strides=1, se_ratio=16, reg=1e-3, **kwargs):
        super(DepthwiseSeparableConv, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.se_ratio = se_ratio
        self.reg = reg
        
        self.dw = layers.DepthwiseConv2D(
            kernel_size, strides, padding="same",
            depthwise_regularizer=regularizers.l2(reg)
        )
        self.pw = layers.Conv2D(filters, 1, kernel_regularizer=regularizers.l2(reg))
        self.bn = layers.BatchNormalization()
        self.se = SEBlock(se_ratio)
        self.proj = (
            layers.Conv2D(filters, 1, kernel_regularizer=regularizers.l2(reg))
            if strides != 1 else None
        )

    def call(self, x):
        residual = x
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        x = tf.nn.swish(x)
        x = self.se(x)
        if self.proj is not None:
            residual = self.proj(residual)
        return x + residual if residual.shape == x.shape else x

    def get_config(self):
        config = super(DepthwiseSeparableConv, self).get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "se_ratio": self.se_ratio,
            "reg": self.reg
        })
        return config

# -------- FibonacciNet (Notebook4e) --------
def create_fibonacci_net(input_shape=(224, 224, 3), reg=1e-3):
    inputs = layers.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(16, 3, padding="same", kernel_regularizer=regularizers.l2(reg))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Conv2D(16, 3, strides=2, padding="same", kernel_regularizer=regularizers.l2(reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)

    # Block 2
    x = layers.Conv2D(28, 3, padding="same", kernel_regularizer=regularizers.l2(reg))(x)
    x = layers.BatchNormalization()(x)
    x2 = layers.Activation("swish")(x)
    x = layers.MaxPooling2D(2)(x)

    # Block 3
    x = layers.Conv2D(44, 3, padding="same", kernel_regularizer=regularizers.l2(reg))(x)
    x = layers.BatchNormalization()(x)
    x3 = layers.Activation("swish")(x)
    x = layers.MaxPooling2D(2)(x)

    # PCB1
    pcb1 = layers.Conv2D(24, 3, padding="same")(x2)
    pcb1 = Avg2MaxPooling()(pcb1)
    pcb1 = layers.Conv2D(24, 3, padding="same")(pcb1)
    pcb1 = Avg2MaxPooling()(pcb1)

    # Block 4
    x = layers.Conv2D(72, 3, padding="same", kernel_regularizer=regularizers.l2(reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.MaxPooling2D(2)(x)

    pcb1 = layers.Resizing(14, 14)(pcb1)
    x = layers.Concatenate()([x, pcb1])
    x = layers.Conv2D(72, 1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Dropout(0.2)(x)

    # PCB2
    pcb2 = layers.Conv2D(24, 3, padding="same")(x3)
    pcb2 = Avg2MaxPooling()(pcb2)
    pcb2 = layers.Conv2D(24, 3, padding="same")(pcb2)
    pcb2 = Avg2MaxPooling()(pcb2)

    # Block 5
    x = layers.Conv2D(115, 3, padding="same", kernel_regularizer=regularizers.l2(reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.MaxPooling2D(2)(x)

    pcb2 = layers.Resizing(7, 7)(pcb2)
    x = layers.Concatenate()([x, pcb2])
    x = layers.Conv2D(115, 1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Dropout(0.3)(x)

    # DWSC tail
    x = DepthwiseSeparableConv(188, reg=reg)(x)
    x = DepthwiseSeparableConv(288, reg=reg)(x)

    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(32, activation="swish", kernel_regularizer=regularizers.l2(reg))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return Model(inputs, outputs)
