import React, { useEffect, useState } from 'react';
import {
  View,
  Text,
  Button,
  ActivityIndicator,
  StyleSheet,
  Platform,
  Alert,
} from 'react-native';
import * as ort from 'onnxruntime-react-native';
import RNFS from 'react-native-fs';
import base64 from 'react-native-base64';

function base64toUint8Array(base64String: string) {
  const binaryString = base64.decode(base64String);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

const App = () => {
  const [session, setSession] = useState<ort.InferenceSession | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const initializeModel = async () => {
      setIsLoading(true);
      setError(null);

      try {
        let modelBase64: string;
        const ortFileName = 'models/plant_classifier.ort';

        if (Platform.OS === 'android') {
          modelBase64 = await RNFS.readFileAssets(ortFileName, 'base64');
        } else {
          const ortPath = `${RNFS.MainBundlePath}/${ortFileName}`;
          const fileExists = await RNFS.exists(ortPath);
          if (!fileExists) {
            throw new Error(`Model file not found at: ${ortPath}`);
          }
          modelBase64 = await RNFS.readFile(ortPath, 'base64');
        }

        const modelArrayBuffer = base64toUint8Array(modelBase64);
        const inferenceSession = await ort.InferenceSession.create(
          modelArrayBuffer,
        );

        setSession(inferenceSession);
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        const errorMessage = `Failed to initialize model: ${msg}`;
        setError(errorMessage);
        Alert.alert('Model Error', errorMessage);
      } finally {
        setIsLoading(false);
      }
    };

    initializeModel();
  }, []);

  const runInference = async () => {
    if (!session) {
      Alert.alert('Inference Error', 'Model not loaded yet.');
      return;
    }

    try {
      const inputName = session.inputNames[0];
      if (!inputName) {
        throw new Error('Could not find input name for the model.');
      }

      const inputShape = [1, 3, 224, 224];
      const inputType = 'float32';
      const flatSize = inputShape.reduce((a, b) => a * b, 1);

      const inputData = new Float32Array(flatSize).fill(0.5);

      const inputTensor = new ort.Tensor(inputType, inputData, inputShape);

      const feeds: Record<string, ort.Tensor> = {
        [inputName]: inputTensor,
      };

      const outputData = await session.run(feeds);
      console.log('Inference output:', outputData);
      Alert.alert('Inference Success', 'Check console logs for output.');
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      const errorMessage = `Error during inference: ${msg}`;
      setError(errorMessage);
      Alert.alert('Inference Error', errorMessage);
    }
  };

  if (isLoading) {
    return (
      <View style={styles.container}>
        <ActivityIndicator size="large" />
        <Text>Loading Model...</Text>
      </View>
    );
  }

  if (error) {
    return (
      <View style={styles.container}>
        <Text style={styles.errorText}>{error}</Text>
        <Button title="Retry" onPress={() => {}} />
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <Text style={styles.title}>ML Model App</Text>
      <Button
        title="Run Inference"
        onPress={runInference}
        disabled={!session}
      />
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  title: {
    fontSize: 24,
    fontWeight: 'bold',
    marginBottom: 20,
  },
  errorText: {
    color: 'red',
    textAlign: 'center',
    marginBottom: 15,
  },
});

export default App;
