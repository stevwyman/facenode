# facenode

This is my reference implementation of a face recognition service. Deployable
as micro-service to serve as "face detection engine" for my [RootNode project](https://github.com/stevwyman/rootnode).

The service is making use of the [deepface project](https://github.com/serengil/deepface).

Use the Dockerfile to build and the container-compose to deploy the service within
your own pod.

## Config

Copy `.env.example` to `.env`, generate a unique
`FACE_RECOGNITION_API_KEY`, and use the same value in RootNode. Keep the
service on the private `genview_network`; do not publish its port.

rootless:

```yaml
services:
  facenode:
    image: localhost/facenode:latest
    container_name: facenode
    env_file:
      - .env
    restart: unless-stopped
    volumes:
      - models:/app/.deepface

volumes:
  models:
    name: models_data
````

```sh
podman run --rm -u root -v models_data:/app/.deepface docker.io/library/alpine:latest chown -R 1001:0 /app/.deepface
````

## Testing

The production compose configuration has no host port. For a deliberate local
test, use a temporary Compose override to publish a port and include the API
key header.

```sh
curl -H "X-API-Key: $FACE_RECOGNITION_API_KEY" -X POST -F "file=@IMG_3256.JPG" http://localhost:8001/detect
```
