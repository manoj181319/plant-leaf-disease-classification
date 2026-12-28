# Plant leaf classifier app

Flutter Android prototype for offline, crop-specific leaf image classification. The crop registry is in `lib/crop_module.dart`; each crop names its model asset, label asset, and input size. The classifier in `lib/crop_classifier.dart` closes the old interpreter when a different crop is selected.

Tomato is the first supported crop. Its bundled float32 LiteRT model takes a 224 × 224 RGB image normalized as `pixel / 127.5 - 1.0`. Output scores follow `assets/models/tomato_labels.json` exactly. The screen in `lib/main.dart` accepts a camera or gallery photo and shows the top supported class and score. This prototype result is not a diagnosis.

From this directory, run `flutter pub get`, then `flutter run` with an Android phone connected. `flutter build apk --debug` creates a debug APK. For an arm64 phone, `flutter build apk --release --target-platform android-arm64` creates an optimized test APK. The model and labels are bundled as assets, so inference does not need an internet connection. The release build currently uses the Flutter template's debug signing key for prototype testing; configure production signing before distribution.
