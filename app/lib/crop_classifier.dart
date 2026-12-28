import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_litert/flutter_litert.dart';
import 'package:image/image.dart' as img;

import 'crop_module.dart';

class CropPrediction {
  const CropPrediction(this.label, this.score, this.inferenceMilliseconds);

  final String label;
  final double score;
  final int inferenceMilliseconds;
}

class CropClassifier {
  Interpreter? _interpreter;
  CropModule? _module;
  List<String> _labels = const [];

  Future<void> selectCrop(CropModule module) async {
    if (_module?.id == module.id && _interpreter != null) return;
    dispose();
    final labels = (jsonDecode(await rootBundle.loadString(module.labelsAsset)) as List)
        .cast<String>();
    final interpreter = await Interpreter.fromAsset(module.modelAsset);
    final inputShape = interpreter.getInputTensor(0).shape;
    final outputShape = interpreter.getOutputTensor(0).shape;
    if (inputShape.join(',') != '1,${module.inputSize},${module.inputSize},3' ||
        outputShape.join(',') != '1,${labels.length}') {
      interpreter.close();
      throw StateError('Model input, output, or label count does not match the crop module.');
    }
    _module = module;
    _labels = labels;
    _interpreter = interpreter;
  }

  Future<CropPrediction> predict(Uint8List imageBytes) async {
    final module = _module;
    final interpreter = _interpreter;
    if (module == null || interpreter == null) {
      throw StateError('Select a crop before predicting.');
    }
    final input = await compute(_prepareImage, (imageBytes, module.inputSize));
    final output = [List<double>.filled(_labels.length, 0)];
    final timer = Stopwatch()..start();
    interpreter.run(input, output);
    timer.stop();
    var best = 0;
    for (var index = 1; index < output[0].length; index++) {
      if (output[0][index] > output[0][best]) best = index;
    }
    return CropPrediction(_labels[best], output[0][best], timer.elapsedMilliseconds);
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _module = null;
    _labels = const [];
  }
}

// Match tf.image.resize's half-pixel bilinear coordinates, then MobileNetV2's
// pixel / 127.5 - 1 preprocessing. The app and Python must use the same rules.
List<List<List<List<double>>>> _prepareImage((Uint8List, int) arguments) {
  final (bytes, size) = arguments;
  final decoded = img.decodeImage(bytes);
  if (decoded == null) throw FormatException('Could not decode this image.');
  final image = img.bakeOrientation(decoded);
  final result = List.generate(size, (_) => List.generate(size, (_) => List<double>.filled(3, 0)));
  for (var y = 0; y < size; y++) {
    final sy = ((y + 0.5) * image.height / size - 0.5).clamp(0.0, (image.height - 1).toDouble());
    final y0 = sy.floor();
    final y1 = math.min(y0 + 1, image.height - 1);
    final wy = sy - y0;
    for (var x = 0; x < size; x++) {
      final sx = ((x + 0.5) * image.width / size - 0.5).clamp(0.0, (image.width - 1).toDouble());
      final x0 = sx.floor();
      final x1 = math.min(x0 + 1, image.width - 1);
      final wx = sx - x0;
      final p00 = image.getPixel(x0, y0);
      final p01 = image.getPixel(x1, y0);
      final p10 = image.getPixel(x0, y1);
      final p11 = image.getPixel(x1, y1);
      for (var channel = 0; channel < 3; channel++) {
        final top = p00[channel] * (1 - wx) + p01[channel] * wx;
        final bottom = p10[channel] * (1 - wx) + p11[channel] * wx;
        result[y][x][channel] = (top * (1 - wy) + bottom * wy) / 127.5 - 1;
      }
    }
  }
  return [result];
}
