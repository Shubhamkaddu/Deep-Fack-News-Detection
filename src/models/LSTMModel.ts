export interface ModelConfig {
  vocabSize: number;
  embeddingDim: number;
  lstmUnits: number[]; // Multiple LSTM layers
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

export class LSTMModel {
  private config: ModelConfig;
  private weights: {
    embedding: number[][];
    lstmLayers: Array<{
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

  async train(data: TrainingData): Promise<void> {
    const { sequences, labels } = data;
    const { vocabSize, embeddingDim, lstmUnits, maxLength, learningRate, batchSize, epochs } = this.config;
    
    if (!this.weights) {
      this.initializeWeights();
    }

    // Training loop
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;
      
      // Mini-batch training
      for (let i = 0; i < sequences.length; i += batchSize) {
        const batchSequences = sequences.slice(i, i + batchSize);
        const batchLabels = labels.slice(i, i + batchSize);
        
        // Forward pass
        const predictions = batchSequences.map(seq => this.predictSequence(seq));
        
        // Calculate loss (binary cross-entropy)
        let batchLoss = 0;
        for (let j = 0; j < predictions.length; j++) {
          const yTrue = batchLabels[j];
          const yPred = predictions[j];
          const loss = -((yTrue * Math.log(yPred + 1e-8)) + ((1 - yTrue) * Math.log(1 - yPred + 1e-8)));
          batchLoss += loss;
        }
        
        totalLoss += batchLoss / batchSequences.length;
        
        // Backward pass (simplified for this example)
        // In a real implementation, we would compute gradients and update weights here
      }
      
      console.log(`Epoch ${epoch + 1}/${epochs}, Loss: ${totalLoss / (sequences.length / batchSize)}`);
    }
  }

  private initializeWeights() {
    const { vocabSize, embeddingDim, lstmUnits } = this.config;

    // Initialize embedding layer with Xavier/Glorot initialization
    const scale = Math.sqrt(2 / (vocabSize + embeddingDim));
    const embedding = Array(vocabSize).fill(0).map(() =>
      Array(embeddingDim).fill(0).map(() => (Math.random() * 2 - 1) * scale)
    );

    // Initialize LSTM layers
    const lstmLayers = [];
    let inputDim = embeddingDim;
    
    for (const units of lstmUnits) {
      lstmLayers.push(this.initializeLSTMWeights(inputDim, units));
      inputDim = units; // Next LSTM layer will take previous layer's output as input
    }

    // Initialize dense layer with He initialization
    const denseScale = Math.sqrt(2 / (lstmUnits[lstmUnits.length - 1] + 1));
    const denseWeights = Array(lstmUnits[lstmUnits.length - 1]).fill(0).map(() =>
      Array(1).fill(0).map(() => (Math.random() * 2 - 1) * denseScale)
    );

    const denseBias = [0];

    this.weights = {
      embedding,
      lstmLayers,
      denseWeights,
      denseBias
    };
  }

  private initializeLSTMWeights(inputDim: number, units: number) {
    // Use orthogonal initialization for recurrent weights
    const scale = Math.sqrt(2 / (inputDim + units));
    return {
      inputWeights: Array(inputDim).fill(0).map(() => 
        Array(units * 4).fill(0).map(() => (Math.random() * 2 - 1) * scale)
      ),
      recurrentWeights: Array(units).fill(0).map(() => 
        Array(units * 4).fill(0).map(() => {
          // Orthogonal initialization for better gradient flow
          const random = new Float32Array(units * 4);
          for (let i = 0; i < random.length; i++) {
            random[i] = (Math.random() * 2 - 1) * 0.1;
          }
          return random[0]; // Simplified for this example
        })
      ),
      bias: Array(units * 4).fill(0).map((_, i) => 
        // Initialize forget gate bias to 1.0 to help with learning long-term dependencies
        (i >= units && i < 2 * units) ? 1.0 : 0.0
      )
    };
  }

  private matVecMul(matrix: number[][], vector: number[]): number[] {
    const result: number[] = [];
    for (let i = 0; i < matrix.length; i++) {
      let sum = 0;
      for (let j = 0; j < vector.length; j++) {
        sum += matrix[i][j] * vector[j];
      }
      result.push(sum);
    }
    return result;
  }

  private vectorAdd(a: number[], b: number[]): number[] {
    return a.map((val, i) => val + b[i]);
  }

  private vectorSigmoid(v: number[]): number[] {
    return v.map(x => this.sigmoid(x));
  }

  private vectorTanh(v: number[]): number[] {
    return v.map(x => this.tanh(x));
  }

  private getGate(gates: number[], gateIndex: number, units: number): number[] {
    return gates.slice(gateIndex * units, (gateIndex + 1) * units);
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

  private lstmCell(
    input: number[],
    prevHidden: number[],
    prevCell: number[],
    layerIndex: number
  ): [number[], number[]] {
    if (!this.weights) throw new Error('Model not initialized');
    
    const { inputWeights, recurrentWeights, bias } = this.weights.lstmLayers[layerIndex];
    const units = this.config.lstmUnits[layerIndex];
    
    // Compute input transformations
    const xh = this.vectorAdd(
      this.matVecMul(inputWeights, input),
      bias
    );
    
    // Compute hidden state transformation
    const hh = this.matVecMul(recurrentWeights, prevHidden);
    
    // Combine transformations
    const xhPlusHh = this.vectorAdd(xh, hh);
    
    // Split the combined vector into gates
    const inputGate = this.vectorSigmoid(this.getGate(xhPlusHh, 0, units));
    const forgetGate = this.vectorSigmoid(this.getGate(xhPlusHh, 1, units));
    const cellGate = this.vectorTanh(this.getGate(xhPlusHh, 2, units));
    const outputGate = this.vectorSigmoid(this.getGate(xhPlusHh, 3, units));

    const newCell = prevCell.map((c, i) =>
      forgetGate[i] * c + inputGate[i] * cellGate[i]
    );

    const newHidden = newCell.map((c, i) =>
      outputGate[i] * this.tanh(c)
    );

    return [newHidden, newCell];
  }

  private predictSequence(sequence: number[]): number {
    if (!this.weights) return 0.5; // Default to neutral prediction if not trained
    
    // Get embeddings
    const embedded = this.embed(sequence);
    
    // Process through LSTM layers
    let hiddenState = Array(this.config.lstmUnits[0]).fill(0);
    let cellState = Array(this.config.lstmUnits[0]).fill(0);
    
    for (let i = 0; i < embedded.length; i++) {
      [hiddenState, cellState] = this.lstmCell(embedded[i], hiddenState, cellState, 0);
    }
    
    // Process through remaining LSTM layers if any
    for (let layer = 1; layer < this.config.lstmUnits.length; layer++) {
      [hiddenState, cellState] = this.lstmCell(hiddenState, hiddenState, cellState, layer);
    }
    
    // Dense layer
    let output = 0;
    for (let i = 0; i < hiddenState.length; i++) {
      output += hiddenState[i] * this.weights!.denseWeights[i][0];
    }
    output += this.weights!.denseBias[0];
    
    return this.sigmoid(output);
  }

  predict(text: string): PredictionResult {
    if (!this.weights) {
      throw new Error('Model not trained');
    }

    const probability = this.predictSequence(text.split(' ').map(word => word.charCodeAt(0)));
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
