from tensorflow.keras import layers, models, optimizers, losses, metrics

def build_dnn(input_dim):
    inp = layers.Input(shape=(input_dim,))
    x = layers.BatchNormalization()(inp)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=optimizers.Adam(1e-3),
        loss=losses.BinaryCrossentropy(),
        metrics=[metrics.AUC(name='auc'), 'accuracy']
    )
    return model
