import json
import math

sine = [round(10 * math.sin(2 * math.pi * i / 64) + 50, 4) for i in range(512)]
trend = [round(100 + 0.3 * i + 2 * math.sin(2 * math.pi * i / 40), 4) for i in range(512)]

with open("k8s/examples/forecast.json", "w") as f:
    json.dump({"entity_id": "series-sine"}, f)
with open("k8s/examples/forecast-context.json", "w") as f:
    json.dump({"context": sine}, f)

infer = {
    "id": "example-1",
    "inputs": [
        {"name": "scaled", "datatype": "FP32", "shape": [1, 512], "data": [0.1] * 512},
        {"name": "missing", "datatype": "FP32", "shape": [1, 512], "data": [0.0] * 512},
        {"name": "time_mask", "datatype": "BOOL", "shape": [1, 1, 17, 17],
         "data": [(row >= col) if col < 16 else (row == 16 or col == 16) for row in range(17) for col in range(17)]},
        {"name": "variate_mask", "datatype": "BOOL", "shape": [17, 1, 1, 1], "data": [True] * 17},
        {"name": "positions", "datatype": "INT64", "shape": [1, 17], "data": list(range(17))},
    ],
}
with open("k8s/examples/infer.json", "w") as f:
    json.dump(infer, f)

def sql_row(name, values):
    return "    ('%s', '%s')" % (name, ",".join(str(v) for v in values))

init_sql = """CREATE TABLE IF NOT EXISTS features (
    entity_id TEXT PRIMARY KEY,
    context TEXT NOT NULL
);
INSERT INTO features (entity_id, context) VALUES
%s,
%s
ON CONFLICT (entity_id) DO NOTHING;
""" % (sql_row("series-sine", sine), sql_row("series-trend", trend))

with open("k8s/feature-db-init.sql", "w") as f:
    f.write(init_sql)

indented = "\n".join("    " + line for line in init_sql.splitlines())
yaml = """apiVersion: v1
kind: ConfigMap
metadata:
  name: feature-db-init
data:
  init.sql: |
%s
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: feature-db
  labels:
    app: feature-db
spec:
  replicas: 1
  selector:
    matchLabels:
      app: feature-db
  template:
    metadata:
      labels:
        app: feature-db
    spec:
      containers:
        - name: postgres
          image: postgres:16-alpine
          imagePullPolicy: IfNotPresent
          ports:
            - containerPort: 5432
          envFrom:
            - secretRef:
                name: inference-db
          env:
            - name: PGDATA
              value: /var/lib/postgresql/data/pgdata
            - name: POSTGRES_HOST_AUTH_METHOD
              value: md5
            - name: POSTGRES_INITDB_ARGS
              value: "--auth-host=md5 --auth-local=trust"
          resources:
            requests:
              cpu: 50m
              memory: 128Mi
            limits:
              cpu: 300m
              memory: 256Mi
          readinessProbe:
            exec:
              command: ["sh", "-c", "pg_isready -U $POSTGRES_USER -d $POSTGRES_DB"]
            initialDelaySeconds: 5
            periodSeconds: 5
          volumeMounts:
            - name: data
              mountPath: /var/lib/postgresql/data
            - name: init
              mountPath: /docker-entrypoint-initdb.d
              readOnly: true
      volumes:
        - name: data
          emptyDir: {}
        - name: init
          configMap:
            name: feature-db-init
---
apiVersion: v1
kind: Service
metadata:
  name: feature-db
  labels:
    app: feature-db
spec:
  type: ClusterIP
  selector:
    app: feature-db
  ports:
    - name: postgres
      port: 5432
      targetPort: 5432
""" % indented
with open("k8s/feature-db.yaml", "w") as f:
    f.write(yaml)
print("generated examples, init.sql and feature-db.yaml")
