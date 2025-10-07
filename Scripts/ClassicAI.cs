using System.IO;
using System.Collections.Generic;
using UnityEngine;
using System.Linq;

[System.Serializable]
public class LayerData
{
    public float[] values;
}

[System.Serializable]
public class ModelData
{
    public List<LayerData> weights = new List<LayerData>();
    public List<LayerData> biases = new List<LayerData>();
}

public class ClassicAI : MonoBehaviour
{
    #region CONSTANTS

    private const float SAVE_INERVAL = 1.0f;

    #endregion

    #region VARIABLES

    [Header("Settings")]

    [SerializeField] private int _quantityOfHiddenLayers = 2;
    [SerializeField] private int _quantityOfNeuronsPerHiddenLayer = 4;

    [Space]

    [SerializeField] private float _startRandomValuesRange = 1.0f;

    [Space]

    [SerializeField] private float _learningRate = 0.001f;

    [Space]

    [SerializeField] private bool Learning = true;

    [Space]

    [SerializeField] private bool _loadModel = true;
    [SerializeField] private bool _saveModel = true;

    [Space]

    [SerializeField] private string _modelPath;
    [SerializeField] private string _modelName = "model";

    [Space]

    [SerializeField] private int _quantityOfEntryNeurons = 1;
    [SerializeField] private int _quantityOfExitNeurons = 1;

    private List<List<float>> _neurons = new List<List<float>>();
    private List<List<float>> _weights = new List<List<float>>();
    private List<List<float>> _bias = new List<List<float>>();

    private List<List<float>> _neuronGradients = new List<List<float>>();
    private List<List<float>> _weightGradients = new List<List<float>>();
    private List<List<float>> _biasGradients = new List<List<float>>();

    [HideInInspector] public List<float> InputData = new List<float>();
    [HideInInspector] public List<float> OutputData = new List<float>();

    private List<float> _targetData = new List<float>();

    public List<List<float>> InputDataExamples = new List<List<float>>();
    public List<List<float>> TargetDataExamples = new List<List<float>>();

    private float _timeToNextSave;

    private string _savePath;

    #endregion

    #region MONO

    private void SaveModel()
    {
        ModelData data = new ModelData();

        foreach (var weightLayer in _weights)
        {
            data.weights.Add(new LayerData { values = weightLayer.ToArray() });
        }

        foreach (var biasLayer in _bias)
        {
            data.biases.Add(new LayerData { values = biasLayer.ToArray() });
        }

        string json = JsonUtility.ToJson(data, true);
        File.WriteAllText(_savePath, json);
    }

    private void LoadModel()
    {
        string json = File.ReadAllText(_savePath);
        ModelData data = JsonUtility.FromJson<ModelData>(json);

        _weights.Clear();
        foreach (var weightLayer in data.weights)
        {
            _weights.Add(new List<float>(weightLayer.values));
        }

        _bias.Clear();
        foreach (var biasLayer in data.biases)
        {
            _bias.Add(new List<float>(biasLayer.values));
        }
    }

    private void Awake()
    {
        _savePath = Path.Combine(_modelPath, _modelName + ".json");

        if (File.Exists(_savePath) && _loadModel)
        {
            string json = File.ReadAllText(_savePath);
            ModelData data = JsonUtility.FromJson<ModelData>(json);

            int layerCount = data.weights.Count + 1;
            List<int> neuronsPerLayer = new List<int>();

            int outputCount = data.biases[data.biases.Count - 1].values.Length;
            neuronsPerLayer.Add(outputCount);

            for (int i = data.weights.Count - 1; i >= 0; i--)
            {
                int nextLayerCount = neuronsPerLayer[0];
                int weightCount = data.weights[i].values.Length;
                int currentLayerCount = weightCount / nextLayerCount;

                neuronsPerLayer.Insert(0, currentLayerCount);
            }

            int inputCount = neuronsPerLayer.First();
            int hiddenLayers = neuronsPerLayer.Count - 2;

            _quantityOfEntryNeurons = inputCount;
            _quantityOfExitNeurons = outputCount;
            _quantityOfHiddenLayers = hiddenLayers;
            _quantityOfNeuronsPerHiddenLayer = neuronsPerLayer[1];
        }

        _neurons.Add(new List<float>());

        for (int i = 0; i < _quantityOfEntryNeurons; i++)
        {
            _neurons[0].Add(0);
        }

        for (int i = 0; i < _quantityOfHiddenLayers; i++)
        {
            _neurons.Add(new List<float>());
        }

        for (int i = 1; i < _quantityOfHiddenLayers + 1; i++)
        {
            for (int j = 0; j < _quantityOfNeuronsPerHiddenLayer; j++)
            {
                _neurons[i].Add(Random.Range(-_startRandomValuesRange, _startRandomValuesRange));
            }
        }

        _neurons.Add(new List<float>());

        for (int i = 0; i < _quantityOfExitNeurons; i++)
        {
            _neurons[_neurons.Count - 1].Add(0);
        }

        for (int i = 1; i < _neurons.Count; i++)
        {
            _weights.Add(new List<float>());

            for (int j = 0; j < _neurons[i - 1].Count * _neurons[i].Count; j++)
            {
                _weights[i - 1].Add(Random.Range(-_startRandomValuesRange, _startRandomValuesRange));
            }
        }

        for (int i = 1; i < _neurons.Count; i++)
        {
            _bias.Add(new List<float>());
            _neuronGradients.Add(new List<float>());

            for (int j = 0; j < _neurons[i].Count; j++)
            {
                _bias[i - 1].Add(Random.Range(-_startRandomValuesRange, _startRandomValuesRange));
                _neuronGradients[i - 1].Add(0);
            }
        }

        for (int i = 0; i < _weights.Count; i++)
        {
            _weightGradients.Add(new List<float>());
            for (int j = 0; j < _weights[i].Count; j++)
            {
                _weightGradients[i].Add(0f);
            }
        }

        for (int i = 0; i < _bias.Count; i++)
        {
            _biasGradients.Add(new List<float>());
            for (int j = 0; j < _bias[i].Count; j++)
            {
                _biasGradients[i].Add(0f);
            }
        }

        if (File.Exists(_savePath) && _loadModel) LoadModel();
    }

    #endregion

    private float ReLU(float value)
    {
        if (value < 0) return 0;

        else return value;
    }

    private float ReLUDerivative(float value)
    {
        if (value > 0) return 1;

        else return 0;
    }

    private float MSEDerivative(float output, float target)
    {
        return 2 * (output - target);
    }

    private void ForwardPropagation()
    {
        for (int i = 1; i < _neurons.Count; i++)
        {
            for (int j = 0; j < _neurons[i].Count; j++)
            {
                float sum = 0;

                for (int k = 0; k < _neurons[i - 1].Count; k++)
                {
                    sum += _weights[i - 1][k * _neurons[i].Count + j] * _neurons[i - 1][k];
                }

                sum += _bias[i - 1][j];

                if (i < _neurons.Count - 1)
                    sum = ReLU(sum);

                _neurons[i][j] = sum;
            }
        }
    }

    private void BackPropagation()
    {
        for (int j = 0; j < _neurons[_neurons.Count - 1].Count; j++)
        {
            float output = _neurons[_neurons.Count - 1][j];
            float target = _targetData[j];

            _neuronGradients[_neuronGradients.Count - 1][j] = MSEDerivative(output, target);
        }

        for (int i = _neurons.Count - 2; i > 0; i--)
        {
            for (int j = 0; j < _neurons[i].Count; j++)
            {
                float sum = 0;

                for (int k = 0; k < _neurons[i + 1].Count; k++)
                {
                    sum += _weights[i][j * _neurons[i + 1].Count + k] * _neuronGradients[i][k];
                }

                float dz_da = ReLUDerivative(_neurons[i][j]);

                _neuronGradients[i - 1][j] = sum * dz_da;
            }
        }

        for (int i = 0; i < _weights.Count; i++)
        {
            for (int j = 0; j < _neurons[i].Count; j++)
            {
                for (int k = 0; k < _neurons[i + 1].Count; k++)
                {
                    _weightGradients[i][j * _neurons[i + 1].Count + k] =
                        _neurons[i][j] * _neuronGradients[i][k];
                }
            }
        }

        for (int i = 0; i < _bias.Count; i++)
        {
            for (int j = 0; j < _bias[i].Count; j++)
            {
                _biasGradients[i][j] = _neuronGradients[i][j];
            }
        }
    }

    private void SGD()
    {
        for (int i = 0; i < _weights.Count; i++)
        {
            for (int j = 0; j < _weights[i].Count; j++)
            {
                _weights[i][j] -= _learningRate * _weightGradients[i][j];
            }
        }

        for (int i = 0; i < _bias.Count; i++)
        {
            for (int j = 0; j < _bias[i].Count; j++)
            {
                _bias[i][j] -= _learningRate * _biasGradients[i][j];
            }
        }
    }

    private void Update()
    {
        if (Learning)
        {
            int randomExample = Random.Range(0, InputDataExamples.Count);

            _neurons[0] = new List<float>(InputDataExamples[randomExample]);
            _targetData = new List<float>(TargetDataExamples[randomExample]);

            ForwardPropagation();

            BackPropagation();

            SGD();
        }

        _neurons[0] = new List<float>(InputData);

        ForwardPropagation();

        OutputData = new List<float>(_neurons[_neurons.Count - 1]);

        _timeToNextSave += Time.deltaTime;

        if (_timeToNextSave >= SAVE_INERVAL && _saveModel)
        {
            SaveModel();

            _timeToNextSave = 0;
        }
    }
}
