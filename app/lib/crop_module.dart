class CropModule {
  const CropModule({
    required this.id,
    required this.name,
    required this.modelAsset,
    required this.labelsAsset,
    required this.gateAsset,
    required this.inputSize,
    required this.minGrayStd,
  });

  final String id;
  final String name;
  final String modelAsset;
  final String labelsAsset;
  final String gateAsset;
  final int inputSize;
  final double minGrayStd;
}

const cropModules = <CropModule>[
  CropModule(
    id: 'tomato',
    name: 'Tomato',
    modelAsset: 'assets/models/tomato_guarded.tflite',
    labelsAsset: 'assets/models/tomato_labels.json',
    gateAsset: 'assets/models/tomato_gate.json',
    inputSize: 224,
    minGrayStd: 10,
  ),
];
