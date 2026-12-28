import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:image_picker/image_picker.dart';

import 'crop_classifier.dart';
import 'crop_module.dart';

void main() => runApp(const PlantLeafApp());

class PlantLeafApp extends StatelessWidget {
  const PlantLeafApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Plant Leaf Classification',
    theme: ThemeData(
      colorScheme: ColorScheme.fromSeed(seedColor: Colors.green),
    ),
    home: const ClassifierScreen(),
  );
}

class ClassifierScreen extends StatefulWidget {
  const ClassifierScreen({super.key});

  @override
  State<ClassifierScreen> createState() => _ClassifierScreenState();
}

class _ClassifierScreenState extends State<ClassifierScreen> {
  final _classifier = CropClassifier();
  final _picker = ImagePicker();
  CropModule _crop = cropModules.first;
  XFile? _photo;
  CropPrediction? _prediction;
  String? _error;
  bool _busy = false;

  @override
  void dispose() {
    _classifier.dispose();
    super.dispose();
  }

  Future<void> _selectCrop(CropModule crop) async {
    if (_busy || crop.id == _crop.id) return;
    setState(() {
      _crop = crop;
      _photo = null;
      _prediction = null;
      _error = null;
    });
    _classifier.dispose();
  }

  Future<void> _choosePhoto(ImageSource source) async {
    if (_busy) return;
    try {
      final photo = await _picker.pickImage(source: source);
      if (photo == null) return;
      setState(() {
        _busy = true;
        _photo = photo;
        _prediction = null;
        _error = null;
      });
      await _classifier.selectCrop(_crop);
      final prediction = await _classifier.predict(await photo.readAsBytes());
      if (!mounted) return;
      setState(() => _prediction = prediction);
    } catch (error) {
      if (!mounted) return;
      setState(() => _error = 'Could not classify this photo: $error');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final prediction = _prediction;
    return Scaffold(
      appBar: AppBar(title: const Text('Plant leaf classification')),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          const Text(
            'Select a plant',
            style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold),
          ),
          DropdownButton<CropModule>(
            value: _crop,
            isExpanded: true,
            items: [
              for (final crop in cropModules)
                DropdownMenuItem(value: crop, child: Text(crop.name)),
            ],
            onChanged: _busy
                ? null
                : (crop) {
                    if (crop != null) _selectCrop(crop);
                  },
          ),
          const Text(
            'Tomato is the first supported plant. More crop modules can be added to the registry.',
          ),
          const SizedBox(height: 20),
          Wrap(
            spacing: 12,
            children: [
              FilledButton.icon(
                onPressed: _busy
                    ? null
                    : () => _choosePhoto(ImageSource.camera),
                icon: const Icon(Icons.camera_alt),
                label: const Text('Take photo'),
              ),
              OutlinedButton.icon(
                onPressed: _busy
                    ? null
                    : () => _choosePhoto(ImageSource.gallery),
                icon: const Icon(Icons.photo_library),
                label: const Text('Choose photo'),
              ),
            ],
          ),
          if (_busy)
            const Padding(
              padding: EdgeInsets.all(16),
              child: LinearProgressIndicator(),
            ),
          if (_photo != null) ...[
            const SizedBox(height: 20),
            Image.file(File(_photo!.path), height: 240, fit: BoxFit.contain),
          ],
          if (_error != null) ...[
            const SizedBox(height: 16),
            Text(
              _error!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ],
          if (prediction?.message != null) ...[
            const SizedBox(height: 20),
            Text(
              'No supported result',
              style: Theme.of(context).textTheme.headlineSmall,
            ),
            Text(prediction!.message!),
          ],
          if (prediction?.label != null) ...[
            const SizedBox(height: 20),
            Text(
              'Possible: ${prediction!.label!.replaceAll('Tomato___', '').replaceAll('_', ' ')}',
              style: Theme.of(context).textTheme.headlineSmall,
            ),
            Text(
              'Model score: ${(prediction.score! * 100).toStringAsFixed(1)}%',
            ),
            Text('Model inference: ${prediction.inferenceMilliseconds} ms'),
            const SizedBox(height: 8),
            const Text(
              'This is a possible match among supported tomato conditions, not a confirmed diagnosis. Unfamiliar images can still pass the checks.',
            ),
          ],
        ],
      ),
    );
  }
}
