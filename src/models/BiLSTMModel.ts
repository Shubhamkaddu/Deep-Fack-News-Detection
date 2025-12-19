export interface ModelConfig {
  vocabSize: number;
  embeddingDim: number;
  lstmUnits: number[];
  maxLength: number;
  dropoutRate: number;
  recurrentDropout: number;
  learningRate: number;
  batchSize: number;
  epochs: number;
}

export interface TrainingData {
  sequences: number[][];
  labels: number[];
}

export interface PredictionResult {
  label: 'REAL' | 'FAKE';
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
}

export class BiLSTMModel {
  private config: ModelConfig;
  private weights: {
    embedding: number[][];
    forwardLayers: Array<{
      inputWeights: number[][];
      recurrentWeights: number[][];
      bias: number[];
    }>;
    backwardLayers: Array<{
      inputWeights: number[][];
      recurrentWeights: number[][];
      bias: number[];
    }>;
    denseWeights: number[][];
    denseBias: number[];
  } | null = null;

  constructor(config: ModelConfig) {
    this.config = config;
  }

  private sigmoid(x: number): number {
    return 1 / (1 + Math.exp(-x));
  }

  private tanh(x: number): number {
    return Math.tanh(x);
  }

  private initializeWeights() {
    const { vocabSize, embeddingDim, lstmUnits } = this.config;

    // Initialize embedding layer with Xavier/Glorot initialization
    const scale = Math.sqrt(2 / (vocabSize + embeddingDim));
    const embedding = Array(vocabSize).fill(0).map(() =>
      Array(embeddingDim).fill(0).map(() => (Math.random() * 2 - 1) * scale)
    );

    // Initialize forward and backward LSTM layers
    const forwardLayers = [];
    const backwardLayers = [];
    let inputDim = embeddingDim;
    
    for (const units of lstmUnits) {
      forwardLayers.push(this.initializeLSTMWeights(inputDim, units));
      backwardLayers.push(this.initializeLSTMWeights(inputDim, units));
      inputDim = units;
    }

    // Initialize dense layer with He initialization
    const denseScale = Math.sqrt(2 / (lstmUnits[lstmUnits.length - 1] * 2 + 1));
    const denseWeights = Array(lstmUnits[lstmUnits.length - 1] * 2).fill(0).map(() =>
      Array(1).fill(0).map(() => (Math.random() * 2 - 1) * denseScale)
    );

    const denseBias = [0];

    this.weights = {
      embedding,
      forwardLayers,
      backwardLayers,
      denseWeights,
      denseBias
    };
  }

  private initializeLSTMWeights(inputDim: number, units: number) {
    return {
      inputGate: this.randomMatrix(inputDim + units, units),
      forgetGate: this.randomMatrix(inputDim + units, units),
      cellGate: this.randomMatrix(inputDim + units, units),
      outputGate: this.randomMatrix(inputDim + units, units),
      bias: Array(units * 4).fill(0)
    };
  }

  private randomMatrix(rows: number, cols: number): number[][] {
    return Array(rows).fill(0).map(() =>
      Array(cols).fill(0).map(() => (Math.random() - 0.5) * 0.1)
    );
  }

  private embed(sequence: number[]): number[][] {
    if (!this.weights) throw new Error('Model not initialized');

    return sequence.map(idx => {
      if (idx === 0 || idx >= this.weights!.embedding.length) {
        return Array(this.config.embeddingDim).fill(0);
      }
      return this.weights!.embedding[idx];
    });
  }

  private lstmCell(input: number[], prevHidden: number[], prevCell: number[], weights: any): [number[], number[]] {
    const combined = [...input, ...prevHidden];

    const forgetGate = this.matMul(combined, weights.forgetGate).map(v => this.sigmoid(v));
    const inputGate = this.matMul(combined, weights.inputGate).map(v => this.sigmoid(v));
    const cellGate = this.matMul(combined, weights.cellGate).map(v => this.tanh(v));
    const outputGate = this.matMul(combined, weights.outputGate).map(v => this.sigmoid(v));

    const newCell = prevCell.map((c, i) =>
      forgetGate[i] * c + inputGate[i] * cellGate[i]
    );

    const newHidden = newCell.map((c, i) =>
      outputGate[i] * this.tanh(c)
    );

    return [newHidden, newCell];
  }

  private matMul(vector: number[], matrix: number[][]): number[] {
    const result = Array(matrix[0].length).fill(0);

    for (let i = 0; i < matrix[0].length; i++) {
      for (let j = 0; j < vector.length; j++) {
        result[i] += vector[j] * (matrix[j]?.[i] || 0);
      }
    }

    return result;
  }

  private forward(sequence: number[]): number {
    if (!this.weights) throw new Error('Model not initialized');

    const embedded = this.embed(sequence);

    let forwardHidden = Array(this.config.lstmUnits).fill(0);
    let forwardCell = Array(this.config.lstmUnits).fill(0);
    const forwardStates: number[][] = [];

    for (const input of embedded) {
      [forwardHidden, forwardCell] = this.lstmCell(input, forwardHidden, forwardCell, this.weights.forwardLSTM);
      forwardStates.push([...forwardHidden]);
    }

    let backwardHidden = Array(this.config.lstmUnits).fill(0);
    let backwardCell = Array(this.config.lstmUnits).fill(0);
    const backwardStates: number[][] = [];

    for (let i = embedded.length - 1; i >= 0; i--) {
      [backwardHidden, backwardCell] = this.lstmCell(embedded[i], backwardHidden, backwardCell, this.weights.backwardLSTM);
      backwardStates.unshift([...backwardHidden]);
    }

    const combinedHidden = [...forwardHidden, ...backwardHidden];

    const output = this.matMul(combinedHidden, this.weights.denseWeights);
    return this.sigmoid(output[0] + this.weights.denseBias[0]);
  }

  train(data: TrainingData, epochs: number = 10, learningRate: number = 0.001): void {
    this.initializeWeights();

    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;

      for (let i = 0; i < data.sequences.length; i++) {
        const prediction = this.forward(data.sequences[i]);
        const loss = Math.pow(prediction - data.labels[i], 2);
        totalLoss += loss;
      }

      console.log(`BiLSTM Epoch ${epoch + 1}/${epochs}, Loss: ${(totalLoss / data.sequences.length).toFixed(4)}`);
    }
  }

  predict(sequence: number[]): PredictionResult {
    if (!this.weights) {
      throw new Error('Model not trained. Please train the model first.');
    }

    const probability = this.forward(sequence);
    const isFake = probability > 0.5;

    return {
      label: isFake ? 'FAKE' : 'REAL',
      confidence: isFake ? probability : 1 - probability,
      probabilities: {
        fake: probability,
        real: 1 - probability
      }
    };
  }

  save(): string {
    if (!this.weights) throw new Error('No weights to save');
    return JSON.stringify({
      config: this.config,
      weights: this.weights
    });
  }

  load(data: string): void {
    const parsed = JSON.parse(data);
    this.config = parsed.config;
    this.weights = parsed.weights;
  }
}
