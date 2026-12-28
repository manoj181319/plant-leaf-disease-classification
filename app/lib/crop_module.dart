class CropModule {
  const CropModule({
    required this.id,
    required this.name,
    required this.modelAsset,
    required this.labelsAsset,
    required this.inputSize,
  });

  final String id;
  final String name;
  final String modelAsset;
  final String labelsAsset;
  final int inputSize;
}

const cropModules = <CropModule>[
  CropModule(
    id: 'tomato',
    name: 'Tomato',
    modelAsset: 'assets/models/tomato_float32.tflite',
    labelsAsset: 'assets/models/tomato_labels.json',
    inputSize: 224,
  ),
];
