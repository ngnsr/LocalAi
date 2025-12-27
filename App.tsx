import React, { useEffect, useState } from 'react';
import {
  View,
  Text,
  Button,
  ActivityIndicator,
  StyleSheet,
  Alert,
  Image,
  Platform,
} from 'react-native';
import * as ort from 'onnxruntime-react-native';
import RNFS from 'react-native-fs';
import base64 from 'react-native-base64';
import { launchImageLibrary } from 'react-native-image-picker';
import ImageResizer from 'react-native-image-resizer';
import jpeg from 'jpeg-js';
import { Buffer } from 'buffer';

(global as any).Buffer = Buffer;

const INPUT_SHAPE = [1, 3, 224, 224] as const;
const INPUT_TYPE = 'float32';

const MODEL_CLASSES = [
  'Apple___Apple_scab',
  'Apple___Black_rot',
  'Apple___Cedar_apple_rust',
  'Apple___healthy',
  'Blueberry___healthy',
  'Cherry_(including_sour)___Powdery_mildew',
  'Cherry_(including_sour)___healthy',
  'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
  'Corn_(maize)___Common_rust_',
  'Corn_(maize)___Northern_Leaf_Blight',
  'Corn_(maize)___healthy',
  'Grape___Black_rot',
  'Grape___Esca_(Black_Measles)',
  'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
  'Grape___healthy',
  'Orange___Haunglongbing_(Citrus_greening)',
  'Peach___Bacterial_spot',
  'Peach___healthy',
  'Pepper,_bell___Bacterial_spot',
  'Pepper,_bell___healthy',
  'Potato___Early_blight',
  'Potato___Late_blight',
  'Potato___healthy',
  'Raspberry___healthy',
  'Soybean___healthy',
  'Squash___Powdery_mildew',
  'Strawberry___Leaf_scorch',
  'Strawberry___healthy',
  'Tomato___Bacterial_spot',
  'Tomato___Early_blight',
  'Tomato___Late_blight',
  'Tomato___Leaf_Mold',
  'Tomato___Septoria_leaf_spot',
  'Tomato___Spider_mites Two-spotted_spider_mite',
  'Tomato___Target_Spot',
  'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
  'Tomato___Tomato_mosaic_virus',
  'Tomato___healthy',
];

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

function base64toUint8Array(base64String: string) {
  const binaryString = base64.decode(base64String);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

export default function App() {
  const [session, setSession] = useState<ort.InferenceSession | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [loadTime, setLoadTime] = useState<number | null>(null);
  const [inferenceTime, setInferenceTime] = useState<number | null>(null);

  useEffect(() => {
    const initializeModel = async () => {
      setIsLoading(true);
      try {
        console.log('Initializing model...');
        const startTime = Date.now();

        const ortFileName = 'models/plant_classifier.ort';
        let modelBase64: string;

        if (Platform.OS === 'android') {
          modelBase64 = await RNFS.readFileAssets(ortFileName, 'base64');
        } else {
          const ortPath = `${RNFS.MainBundlePath}/${ortFileName}`;
          if (!(await RNFS.exists(ortPath)))
            throw new Error(`Model not found at ${ortPath}`);
          modelBase64 = await RNFS.readFile(ortPath, 'base64');
        }

        const buffer = base64toUint8Array(modelBase64);

        // NOTE: test if it's really slower on GPU ?
        // const executionProviders = Platform.select({
        //   android: ['nnapi'],
        //   ios: ['coreml'],
        //   default: ['cpu'],
        // })!;

        const s = await ort.InferenceSession.create(buffer, {
          // executionProviders,
          graphOptimizationLevel: 'all',
        });
        setSession(s);
        setLoadTime(Date.now() - startTime);
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        console.error('Model load error:', msg);
        setError(msg);
        Alert.alert('Model Error', msg);
      } finally {
        setIsLoading(false);
      }
    };

    initializeModel();
  }, []);

  const selectImage = async () => {
    setPrediction(null);
    setConfidence(null);
    setImageUri(null);
    setInferenceTime(null);

    const result = await launchImageLibrary({
      mediaType: 'photo',
      quality: 0.8,
    });
    if (result.assets && result.assets[0]?.uri) {
      setImageUri(result.assets[0].uri);
    }
  };

  const processImageToTensor = async (uri: string): Promise<Float32Array> => {
    const resized = await ImageResizer.createResizedImage(
      uri,
      224,
      224,
      'JPEG',
      100,
    );
    const base64Data = await RNFS.readFile(resized.uri, 'base64');
    const raw = jpeg.decode(Buffer.from(base64Data, 'base64'), {
      useTArray: true,
    });
    const floatData = new Float32Array(3 * 224 * 224);

    for (let i = 0; i < 224 * 224; i++) {
      floatData[i] = (raw.data[i * 4] / 255 - MEAN[0]) / STD[0]; // R
      floatData[i + 224 * 224] = (raw.data[i * 4 + 1] / 255 - MEAN[1]) / STD[1]; // G
      floatData[i + 2 * 224 * 224] =
        (raw.data[i * 4 + 2] / 255 - MEAN[2]) / STD[2]; // B
    }

    return floatData;
  };

  const softmax = (arr: Float32Array): number[] => {
    const max = Math.max(...arr);
    const exps = arr.map(v => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(v => v / sum);
  };

  const runInference = async () => {
    if (!session || !imageUri) {
      Alert.alert('Error', 'Model or image missing');
      return;
    }

    setIsLoading(true);
    try {
      const startTime = Date.now();
      const inputName = session.inputNames[0];
      const inputData = await processImageToTensor(imageUri);
      const tensor = new ort.Tensor(INPUT_TYPE, inputData, INPUT_SHAPE);
      const output = await session.run({ [inputName]: tensor });
      const outTensor = output[session.outputNames[0]];

      if (!outTensor?.cpuData) throw new Error('Invalid output tensor');

      const probs = softmax(outTensor.cpuData as Float32Array);
      let maxIndex = 0;
      let maxProb = probs[0];
      for (let i = 1; i < probs.length; i++) {
        if (probs[i] > maxProb) {
          maxProb = probs[i];
          maxIndex = i;
        }
      }

      setPrediction(MODEL_CLASSES[maxIndex]);
      setConfidence(maxProb * 100);
      setInferenceTime(Date.now() - startTime);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error('Inference error:', msg);
      setError(msg);
      Alert.alert('Inference Error', msg);
    } finally {
      setIsLoading(false);
    }
  };

  if (isLoading)
    return (
      <View style={styles.container}>
        <ActivityIndicator size="large" />
        <Text>Loading…</Text>
      </View>
    );

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Plant Disease Classifier</Text>
      {imageUri && <Image source={{ uri: imageUri }} style={styles.image} />}
      <Button title="Select Image" onPress={selectImage} />
      <Button
        title="Run Prediction"
        onPress={runInference}
        disabled={!session || !imageUri}
      />
      {prediction && (
        <Text style={styles.result}>
          Prediction: {prediction} ({confidence?.toFixed(2)}%)
        </Text>
      )}
      {loadTime && <Text>Model load time: {loadTime} ms</Text>}
      {inferenceTime && <Text>Inference time: {inferenceTime} ms</Text>}
      {error && <Text style={styles.error}>{error}</Text>}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  title: { fontSize: 24, fontWeight: 'bold', marginBottom: 15 },
  image: { width: 200, height: 200, marginVertical: 15, borderRadius: 8 },
  result: { marginTop: 20, fontSize: 18, fontWeight: 'bold' },
  error: { color: 'red', marginTop: 10 },
});
