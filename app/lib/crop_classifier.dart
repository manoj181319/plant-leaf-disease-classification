import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_litert/flutter_litert.dart';
import 'package:image/image.dart' as img;

import 'crop_module.dart';

class CropPrediction {
  const CropPrediction({
    this.label,
    this.score,
    this.message,
    required this.inferenceMilliseconds,
  });

  final String? label;
  final double? score;
  final String? message;
  final int inferenceMilliseconds;
}

class CropClassifier {
  Interpreter? _interpreter;
  CropModule? _module;
  List<String> _labels = const [];
  List<double> _gateWeights = const [];
  double _gateBias = 0;
  double _gateThreshold = 0;
  int _scoreOutput = 0;
  int _featureOutput = 1;

  Future<void> selectCrop(CropModule module) async {
    if (_module?.id == module.id && _interpreter != null) return;
    dispose();
    final labels = (jsonDecode(
      await rootBundle.loadString(module.labelsAsset),
    ) as List).cast<String>();
    final gate = jsonDecode(
      await rootBundle.loadString(module.gateAsset),
    ) as Map<String, dynamic>;
    final weights = (gate['weights'] as List)
        .map((value) => (value as num).toDouble())
        .toList();
    final interpreter = await Interpreter.fromAsset(module.modelAsset);
    final inputShape = interpreter.getInputTensor(0).shape;
    final outputShapes = [
      for (var i = 0; i < 2; i++)
        interpreter.getOutputTensor(i).shape.join(','),
    ];
    final scoreOutput = outputShapes.indexOf('1,${labels.length}');
    final featureOutput = outputShapes.indexOf('1,${weights.length}');
    if (inputShape.join(',') != '1,${module.inputSize},${module.inputSize},3' ||
        weights.length != 1280 ||
        scoreOutput < 0 ||
        featureOutput < 0 ||
        scoreOutput == featureOutput) {
      interpreter.close();
      throw StateError(
        'Model, gate, or label count does not match the crop module.',
      );
    }
    _module = module;
    _labels = labels;
    _gateWeights = weights;
    _gateBias = (gate['bias'] as num).toDouble();
    _gateThreshold = (gate['threshold'] as num).toDouble();
    _scoreOutput = scoreOutput;
    _featureOutput = featureOutput;
    _interpreter = interpreter;
  }

  Future<CropPrediction> predict(Uint8List imageBytes) async {
    final module = _module;
    final interpreter = _interpreter;
    if (module == null || interpreter == null) {
      throw StateError('Select a crop before predicting.');
    }
    final prepared = await compute(_prepareImage, (
      imageBytes,
      module.inputSize,
    ));
    if (prepared.grayStd < module.minGrayStd) {
      return const CropPrediction(
        message: 'This photo has too little visible detail. Take a clear photo of a tomato leaf.',
        inferenceMilliseconds: 0,
      );
    }
    final scores = [List<double>.filled(_labels.length, 0)];
    final features = [List<double>.filled(_gateWeights.length, 0)];
    final timer = Stopwatch()..start();
    interpreter.runForMultipleInputs(
      [prepared.input],
      {_scoreOutput: scores, _featureOutput: features},
    );
    timer.stop();
    var gateLogit = _gateBias;
    for (var index = 0; index < _gateWeights.length; index++) {
      gateLogit += features[0][index] * _gateWeights[index];
    }
    final tomatoMatch = 1 / (1 + math.exp(-gateLogit));
    if (tomatoMatch < _gateThreshold) {
      return CropPrediction(
        message: 'This image does not match the supported tomato-leaf examples closely enough. Check the selected plant and take another leaf photo.',
        inferenceMilliseconds: timer.elapsedMilliseconds,
      );
    }
    var best = 0;
    for (var index = 1; index < scores[0].length; index++) {
      if (scores[0][index] > scores[0][best]) best = index;
    }
    return CropPrediction(
      label: _labels[best],
      score: scores[0][best],
      inferenceMilliseconds: timer.elapsedMilliseconds,
    );
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _module = null;
    _labels = const [];
    _gateWeights = const [];
    _gateBias = 0;
    _gateThreshold = 0;
  }
}

// Match tf.image.resize's half-pixel bilinear coordinates, then MobileNetV2's
// pixel / 127.5 - 1 preprocessing. The app and Python must use the same rules.
({List<List<List<List<double>>>> input, double grayStd}) _prepareImage(
  (Uint8List, int) arguments,
) {
  final (bytes, size) = arguments;
  final decoded = img.decodeImage(bytes);
  if (decoded == null) throw FormatException('Could not decode this image.');
  final image = img.bakeOrientation(decoded);
  final result = List.generate(
    size,
    (_) => List.generate(size, (_) => List<double>.filled(3, 0)),
  );
  var graySum = 0.0;
  var graySquareSum = 0.0;
  for (var y = 0; y < size; y++) {
    final sy = ((y + 0.5) * image.height / size - 0.5).clamp(
      0.0,
      (image.height - 1).toDouble(),
    );
    final y0 = sy.floor();
    final y1 = math.min(y0 + 1, image.height - 1);
    final wy = sy - y0;
    for (var x = 0; x < size; x++) {
      final sx = ((x + 0.5) * image.width / size - 0.5).clamp(
        0.0,
        (image.width - 1).toDouble(),
      );
      final x0 = sx.floor();
      final x1 = math.min(x0 + 1, image.width - 1);
      final wx = sx - x0;
      final p00 = image.getPixel(x0, y0);
      final p01 = image.getPixel(x1, y0);
      final p10 = image.getPixel(x0, y1);
      final p11 = image.getPixel(x1, y1);
      var gray = 0.0;
      for (var channel = 0; channel < 3; channel++) {
        final top = p00[channel] * (1 - wx) + p01[channel] * wx;
        final bottom = p10[channel] * (1 - wx) + p11[channel] * wx;
        final value = top * (1 - wy) + bottom * wy;
        result[y][x][channel] = value / 127.5 - 1;
        gray += value * const [0.299, 0.587, 0.114][channel];
      }
      graySum += gray;
      graySquareSum += gray * gray;
    }
  }
  final count = (size * size).toDouble();
  final mean = graySum / count;
  return (
    input: [result],
    grayStd: math.sqrt(math.max(0, graySquareSum / count - mean * mean)),
  );
}
