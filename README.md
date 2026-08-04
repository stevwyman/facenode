# facenode

This is my reference implementation of a face recognition service. Deployable
as micro-service to serve as "face detection engine" for my [RootNode project](https://github.com/stevwyman/rootnode).

The service is making use of the [deepface project](https://github.com/serengil/deepface).

Use the Dockerfile to build and the container-compose to deploy the service within
your own pod.

## Config

rootless:

```yaml
services:
  deepface:
    image: localhost/deepface:latest
    container_name: deepface
    env_file:
      - .env
    ports:
      - "8001:8000"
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

You can access the service once deployed with a simple curl command sending
a picture.

```sh
curl -X POST -F "file=@IMG_3256.JPG" http://localhost:8001/detect
```
