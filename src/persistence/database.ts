import Dexie from "dexie";
const keys = {
  moduleProgress: "moduleId",
  quizAttempts: "++id",
  exerciseAttempts: "++id",
  codeDrafts: "exerciseId",
  labProgress: "labId",
  predictionLogs: "++id",
  reviewCards: "id",
  reviewEvents: "++id",
  capstoneSubmissions: "++id",
  settings: "key",
  meta: "key",
};
export type TableName = keyof typeof keys;
export const TABLE_NAMES = Object.freeze(Object.keys(keys) as TableName[]);
export class LearningDatabase extends Dexie {
  readonly schemaVersion = 1;
  constructor(name = "llm-learning") {
    super(name);
    this.version(this.schemaVersion).stores(keys);
  }
}
